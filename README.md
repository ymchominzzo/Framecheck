# framecheck

Post-generation pixel inspection for generated images. framecheck takes a
finished image file and measures it against a declared spec: colour
distribution, pixel identity inside a protected region, OCR text, resolution
and aspect ratio, mean-colour drift, and colour-mask motion proxies
(contact distance, bbox intrusion, slot occupancy — for measuring generated
action frames after the fact, where a pre-generation planner such as choreo
can only declare intent). Every check returns a plain dict (JSON from the
CLI) with the measured values, the threshold used, and a verdict.

framecheck only detects and measures. It never regenerates anything and
contains no automatic regeneration loop: after reading a verdict, a human
or an agent decides whether to regenerate, edit the declaration, or accept
the frame. A `regenerate_candidate` verdict is a measurement label, not an
instruction.

## Role in the toolchain

Three layers, three different inputs:

| Tool | Input | When | Question it answers |
|---|---|---|---|
| stillframe | image spec | before generation | What should this image be? (spec engine) |
| canvaslint | prompt / declaration | before generation | Is the declaration itself well-formed? (declaration lint) |
| **framecheck** | **finished image file** | **after generation** | **Does the result match the declaration, in the parts that can be measured?** |

framecheck never sees the prompt and never judges intent. It only measures
pixels. A passing framecheck verdict means "the measurable properties match
the declaration within tolerance" — nothing more.

## Checks

1. **Palette** — quantized colour histogram (default 4 bits per channel,
   16 levels per channel) with top-colour shares. Against a declared palette,
   deviation is the total-variation distance
   `0.5 × Σ|observed_share − declared_share|` over quantized buckets, in
   [0, 1]. Above the tolerance (default **0.15, an assumed value**, not a
   measured standard) the verdict is `regenerate_candidate`.
   Reported RGB values are bucket centres (pure red reports as `#F80808`),
   not pixel-exact colours; declared colours are mapped into the same
   buckets before comparison.
2. **Label identity** — pixel match rate of two images inside a protected
   bounding box `(x0, y0, x1, y1)`, x1/y1 exclusive. For product labels and
   logos that generation must not alter. Default threshold **0.99 exact-pixel
   match (assumed value)**; `channel_tolerance` allows near-exact matching.
3. **OCR text** — `compare_text(expected, observed)` normalises whitespace
   and case, then reports match/mismatch with character-level diff spans.
   Punctuation and digits are not normalised. `ocr_image(path)` runs the
   external `tesseract` CLI if installed; if it is not, it returns
   `{"available": false, ...}` and recognises nothing — framecheck does not
   bundle an OCR engine and never fabricates recognised text.
4. **Dimensions** — measured width/height/aspect vs declared values.
   Width/height are exact; aspect (`"16:9"`, `"16/9"`, or a float) is judged
   by relative error, default tolerance **0.01 (assumed value)**.
5. **Colour drift** — mean-colour Euclidean distance in RGB space between
   two images, for upscale inspection (sizes may differ). Default threshold
   **10.0 on the 0–255 scale (assumed value)**. This measures overall colour
   only; it says nothing about detail, seams, or sharpness.

6. **Contact proxy** — `blade_contact(image, colour_a, colour_b)`: minimum
   Euclidean distance between the two declared-colour masks (a pixel joins a
   mask when every channel is within `tolerance`, default **32 per channel,
   assumed**), the closest pair, and their midpoint as `contact_point`.
   `contact` when distance ≤ `contact_threshold_px` (default **2.0 px,
   assumed**); `expect_contact=False` inverts the judgement for separation
   beats. Verdicts: `pass`, `no_contact_detected`, `unexpected_contact`.
7. **Penetration proxy** — `penetration_proxy(image, attack_colour,
   torso_bbox)`: how far attack-colour pixels intrude into the declared
   torso rectangle. Depth of an inside pixel is its distance to the nearest
   bbox edge (edge row/column = depth 1); reports `max_depth_px`,
   `depth_ratio` (max depth / min(bbox width, height)), `deepest_point`,
   and the inside share of the mask. Passes when max depth ≤
   `allowed_depth_px` (default 0). Verdict: `penetration_proxy_exceeded`.
8. **Formation proxy** — `formation_proxy(image, slots, occupant_colour=…)`
   (or `background_colour=…` for non-background pixels): per-slot occupancy
   of declared slots (`[[x, y], …]` or a grid
   `{"origin", "cols", "rows", "dx", "dy"}`), where occupied means a mask
   pixel within `slot_radius_px` (default **12.0 px, assumed**) of the slot
   centre. Reports `occupied_count` vs `expected_count` (default: all
   slots), `missing_slots`, and the centroid of occupied slot centres vs
   the declared centroid (`centroid_deviation_px`, optionally judged by
   `centroid_tolerance_px`). Verdict: `formation_proxy_mismatch`.
   `motion_check(image, spec)` runs any combination of 6–8 from one spec
   dict (`contact` / `penetration` / `formation` keys).

   **Missing or ambiguous masks are `human_review`, never a failure.** If a
   mask is empty (colour absent, occluded, blurred, or declared wrong —
   indistinguishable from pixels), covers more than `max_mask_share`
   (default 0.5) of the frame (likely background contamination), the two
   declared contact colours cannot be separated at the given tolerance, or
   no occupant/background colour is declared, the verdict is
   `human_review` with `severity: "warning"` lint including rule
   `human_review_required`, empty `errors`, and CLI exit code 3. It is
   explicitly not a regeneration candidate: a human looks first, then a
   human/agent decides. In `motion_check`, any `human_review` part makes
   the whole verdict `human_review`.

   **Trace linking (trace/1).** Every check accepts an optional `trace_id`
   — a single id or a `"beat:..>shot:..>frame:.."` chain string — echoed
   verbatim into the result (`trace_id` + `trace_schema: "trace/1"`) so a
   beat → shot → frame → check chain stays linked across tools. framecheck
   does not parse or validate it.

All default thresholds are starting assumptions, labelled as such in every
result dict (`*_basis` fields). Tune them per product and record the basis
when you do.

## Usage

Install: `pip install -r requirements.txt` (Pillow only).

### CLI

Each command prints one JSON object. Exit codes: `0` pass / measured,
`1` check failed, `2` usage, I/O, or OCR-unavailable error, `3` human
review required (mask missing/ambiguous — not a failure, not a
regeneration instruction). Every command accepts `--trace-id`.

```bash
# Palette extraction only
python3 framecheck.py palette result.png

# Declared-palette check, canonical palette form (exit 1 = regeneration candidate)
python3 framecheck.py palette result.png \
  --declared-json '[{"hex":"#FF0000","share":0.5},{"hex":"#0000FF","share":0.5}]'
python3 framecheck.py palette result.png --declared-file palette.json --tolerance 0.15

# Label preservation: region must be pixel-identical to the source
python3 framecheck.py label source.png result.png --bbox 10,10,50,30

# OCR text judgement (observed text from any OCR engine)
python3 framecheck.py text --expected "Hello World" --observed "hello  world"

# OCR via external tesseract, compared with the expected text
python3 framecheck.py ocr result.png --expected "Hello World"

# Resolution / aspect
python3 framecheck.py dimensions result.png --width 160 --height 90 --aspect 16:9

# Upscale colour drift
python3 framecheck.py drift source.png upscaled.png

# Motion proxies (colour masks; exit 3 = human_review)
python3 framecheck.py contact frame.png --colour-a '#FF0000' --colour-b '#0000FF' \
  --trace-id 'beat:b3>shot:s1>frame:f12'
python3 framecheck.py contact frame.png --colour-a '#FF0000' --colour-b '#0000FF' \
  --expect no-contact
python3 framecheck.py penetration frame.png --attack-colour '#FF0000' \
  --torso-bbox 50,20,90,80
python3 framecheck.py formation frame.png \
  --grid-json '{"origin":[20,20],"cols":2,"rows":2,"dx":40,"dy":40}' \
  --occupant-colour '#00FF00'
python3 framecheck.py motion frame.png --spec-file motion-spec.json
```

### Library

```python
import framecheck as fc

fc.extract_palette("result.png", top_n=8)
fc.palette_check("result.png",
                 [{"hex": "#FF0000", "share": 0.5},
                  {"hex": "#0000FF", "share": 0.5}],
                 tolerance=0.15)
fc.label_identity("source.png", "result.png", bbox=(10, 10, 50, 30))
fc.compare_text("Hello World", ocr_output)
fc.ocr_image("result.png")            # {"available": False, ...} without tesseract
fc.check_dimensions("result.png", expected_width=160, expected_aspect="16:9")
fc.color_drift("source.png", "upscaled.png")
fc.blade_contact("frame.png", "#FF0000", "#0000FF",
                 trace_id="beat:b3>shot:s1>frame:f12")
fc.penetration_proxy("frame.png", "#FF0000", torso_bbox=(50, 20, 90, 80))
fc.formation_proxy("frame.png",
                   {"origin": [20, 20], "cols": 2, "rows": 2,
                    "dx": 40, "dy": 40},
                   occupant_colour="#00FF00")
fc.motion_check("frame.png",
                {"contact": {"colour_a": "#FF0000", "colour_b": "#0000FF"},
                 "penetration": {"attack_colour": "#FF0000",
                                 "torso_bbox": [50, 20, 90, 80]}},
                trace_id="beat:b3>shot:s1>frame:f12")
```

Functions accept file paths or PIL `Image` objects (except `ocr_image`,
which needs a path for the external engine). Results are JSON-serialisable
dicts with `passed` and `verdict` fields.

## Limits

- **Only the measurable part is measured.** Mood, emotion, symbolism,
  aesthetic quality, composition intent, and whether the image "feels right"
  cannot be measured from pixels; framecheck does not score them. Judging
  them here would be false precision.
- **OCR is an external dependency.** The string-comparison judgement is
  implemented; recognition is not. Without tesseract installed, `ocr_image`
  honestly reports `available: false`. OCR accuracy, language packs, and
  preprocessing are the engine's concern, not framecheck's.
- **Palette comparison is distribution-level.** It catches "wrong colours in
  wrong proportions", not "right colours in the wrong places". Placement
  needs a region check (label identity) or a human.
- **Label identity is pixel-exact by default.** Recompression, resampling,
  or a 1-pixel shift inside the bbox will lower the match rate even if the
  label looks unchanged. Use `channel_tolerance` / a lower threshold for
  lossy pipelines, and record why.
- **Drift compares means only.** A blurred or seam-damaged upscale can pass
  drift while looking worse. Seam/sharpness detection is not implemented.
- **Thresholds are assumed defaults**, not calibrated standards. The 0.15
  palette tolerance in particular has no measured basis yet; treat verdicts
  near the boundary as "review", not truth.
- **Motion proxies measure colours, not things.** There is no semantic
  blade/body/person detection here. The proxies presuppose colour
  separation: the tracked blade/body/figure must actually carry the
  declared colour, distinct from everything else in frame. Occlusion (the
  colour is hidden), motion blur (the colour is smeared below tolerance),
  similar colours (background or costume joins the mask), and lighting
  shifts all break them — usually into `human_review`, sometimes into a
  confident wrong number.
- **What stays human-eye work:** whether contact happened at the right
  moment in the beat (one frame's distance says nothing about timing),
  whether bbox intrusion reads as penetration rather than passing in
  front of or behind the body, whether the figure occupying a slot is the
  right person (two figures in one slot count once; a same-coloured prop
  counts as an occupant), and whether a `human_review` frame is actually
  fine. The proxies narrow down which frames to look at; they do not
  replace looking.
- **No automatic regeneration.** Detection only. A failed or
  `human_review` verdict is input to a human/agent decision, never a
  trigger this tool pulls itself.

## Tests

`python3 test_framecheck.py` — generates its own images with PIL (no
fixtures), 51 checks, ends with `ALL PASS`. Measured on Pillow 10.2.0,
2026-12-18, in an environment without tesseract:

| Case | Measured result |
|---|---|
| Half red / half blue palette extraction | 2 buckets, shares 0.5 / 0.5 (`#F80808`, `#0808F8` bucket centres) |
| Declared palette = observed | TVD 0.0, pass |
| Declared 0.6/0.4 vs observed 0.5/0.5 | TVD 0.1 ≤ 0.15, pass |
| Declared green vs red/blue image | TVD 1.0 > 0.15, `regenerate_candidate` |
| Label identical, background changed | match rate 1.0 over 800 px, pass |
| Half the label overwritten | match rate 0.5, `label_altered` |
| `compare_text("Hello   World\n2026", "  hello world 2026 ")` | match after normalisation |
| `compare_text("K-Prompt 2026", "K-Prompt 2025")` | mismatch, diff `6`→`5` at span [12,13), similarity 0.923077 |
| `ocr_image` without tesseract | `available: false`, text `null`, CLI exit 2 |
| 160×90 vs declared 16:9 | aspect 1.777778, pass |
| 160×90 vs declared 1:1 | relative error 0.777778, `dimension_mismatch` |
| Drift, identical image | distance 0.0, pass |
| Drift, black vs white | distance 441.672956, `colour_drift` |
| Drift, grey 100 → 103 (one channel, resized) | distance 3.0 ≤ 10.0, pass |
| CLI exit codes | pass 0, palette fail 1, OCR unavailable 2 |
| Contact proxy, adjacent red/blue bars (1 px gap) | distance 1.0, contact point [29.5, 45.0], pass, trace_id echoed |
| Contact proxy, bars 31 px apart | `no_contact_detected`; passes with `expect_contact=False` |
| Contact proxy, empty mask / inseparable colours / 60% mask | `human_review`, warning lint, no errors, CLI exit 3 |
| Penetration proxy, bar reaching 20 px into 40-px-wide torso bbox | depth 20, ratio 0.5, 200 inside px, `penetration_proxy_exceeded` |
| Penetration proxy, bar stops outside bbox / colour absent | pass depth 0 / `human_review` |
| Formation proxy, 2×2 grid all occupied / one empty | occupied 4, deviation 0.0 / occupied 3, missing [3], deviation 9.428138 px |
| `motion_check` with one unmeasurable part | overall `human_review`, trace_id on every sub-result |

## Common schema (verdict/1)

stillframe, canvaslint, framecheck and choreo share one verdict schema.
Every framecheck check result merges the common fields with its measured
fields (existing fields such as the legacy string `verdict` are kept):

```json
{"schema": "verdict/1", "tool": "framecheck", "passed": true,
 "lint": [{"rule": "palette", "ok": true, "severity": "error",
           "detail": "total_variation_distance 0.000000 vs tolerance 0.15"}],
 "errors": [], "warnings": [],
 "check": "palette", "verdict": "pass", "total_variation_distance": 0.0}
```

- `lint[]` items are `{rule, ok, severity, detail, line?}` (at least one
  per check). `severity` uses only the SARIF 2.1.0 `level` vocabulary
  (`error|warning|note|none`); `warn` is never emitted.
  `errors`/`warnings` are the failed lint items split by severity.
- Tool-specific extra fields are allowed; the object is plain JSON,
  shaped to ride in MCP `structuredContent` under an `outputSchema`.
- Declared palette input is the canonical form
  `[{name?, hex: "#RRGGBB", share, colorspace?}]` (CSS Color 4 hex,
  sRGB; legacy `rgb` dicts and `(colour, share)` pairs still accepted).
  A name-only entry is rejected — hex is required to measure pixels.
  `colorspace` is a declared name string, default `srgb`; `unknown` (or
  any non-sRGB space) is preserved, never guessed, draws a
  `palette_colorspace` warning, and is measured as sRGB without
  conversion. `extract_palette` also returns this canonical form as
  `palette`.

Sources:

- Severity vocabulary: SARIF 2.1.0 `level` (`error|warning|note|none`) — https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html
- Verdict object shape: MCP `outputSchema` (JSON Schema 2020-12) + `structuredContent` object — https://modelcontextprotocol.io/specification/2025-06-18/server/tools , https://json-schema.org/draft/2020-12/schema
- Palette hex: CSS Color 4 hex notation (sRGB) — https://www.w3.org/TR/css-color-4/#hex-notation
- Colour space is declared by name string, never guessed; unknown stays explicit `unknown` (ASWF Color Interop ID, ACES AMF sidecar) — https://www.openworkflowgraph.org/color
- Pin the OCIO config version; one identical config across tools is the single source of truth — https://divfx.tashitrieu.com/wiki/color-management/
- Developer practice: ESLint JSON (ruleId/severity/line/message) alongside a SARIF formatter; the CI gate is the exit code — https://www.rushis.com/sarif-the-universal-translator-for-code-scanners/

## License

PolyForm Noncommercial License 1.0.0 — see [LICENSE](LICENSE).

Commercial use is permitted only with a K-Prompt purchase receipt and prior written permission from the copyright holder.
상업 이용은 k-prompt 구매 영수증이 있고 저작권자 서면 허가를 받은 경우에만 가능하다.

## 영상 시간축·역변환 (video_check.py, 2026-12-18)

`extract_frames`(ffmpeg 없으면 available:false), `video_time_check`(프레임 시퀀스:
깜빡임, 팔레트 drift, 마스크 중심 궤적, 접촉 타이밍 시리즈, 관통 시리즈 — 전부 색상 프록시,
동일인물·의미 접촉 증명 아님), `inverse_suggestions`(측정값→수정 방향·양, 루프 상한/단위/한 변인 규칙).
테스트: `python3 test_video_check.py`.

## 시간축 검사 확장 (2026-12-19)

`timeline_check`: 연속성 diff(픽셀 평균 절대차), 검은 구간, 복제 프레임,
박자 격자(beat_grid), 이음새 시트(seam_sheet, 사람 눈용). PASS 의미 축소:
묻지 않은 변수 목록과 human_eye_unconfirmed을 항상 동반, 수치 통과=품질 아님.
임계값은 가정값. directingskill timeline-spec → choreo timeline_compile
체크리스트를 입력으로 받을 수 있다.

## 벡터 층 프록시 (video_check.py, 2026-12-19)

스타일·배경·카메라 벡터 층 설계(3·5.9·8절)의 사후 측정 프록시. 생성 결과 프레임
시퀀스에서 선언과 대조한다. 전부 색 마스크·색 통계 프록시이며 의미 인식도, 생성기
준수 증명도 아니다. 임계값은 가정값.

- `vector_layer_proxies(frames, fps=24, subject_colour=None, camera_colour=None,
  background_layers=None, declared_palette=None, camera_direction=None,
  max_lag_frames=12, tolerance=None, palette_bits=None, palette_tolerance=None,
  drift_threshold=None, trace_id=None)`:
  - **카메라 추종 지연 상관** `camera_follow`: 피사체 색 마스크 중심 속도(리더)와
    카메라 운동 프록시(팔로워)의 `zero_lag_r`·`best_lag_frames`·`best_lag_r`.
    카메라 프록시는 `camera_colour` 마스크 속도, 없으면 `-평균 배경 층 속도`
    (시차가 −카메라 방향이므로). 지연 결합은 동시 상관이 낮고 지연 상관이 높다.
  - **시차 방향 부호·깊이 단조** `parallax`: `background_layers=[{name?, colour,
    depth}]`를 깊이 순(near 먼저)으로 정렬해 층별 `mean_velocity_x`를 잰다.
    `camera_direction`(+1 우/−1 좌, 미지정이면 배경 운동 반대부호로 추정)에 대해
    모든 층 속도 부호가 반대인지(`sign_ok`), `|v_near| >= |v_mid| >= |v_far|`인지
    (`monotone_by_depth`), 프레임별 부호 일치 비율(`sign_ok_frame_share`).
  - **팔레트 비중·스타일 표류 프록시** `palette`·`style_drift_proxy`: 선언
    팔레트(`declared_palette`) 대비 프레임별 양자화 색 분포 TVD(min/mean/max,
    `palette_share_proxy`)와 첫 프레임 대비 팔레트 TVD(`max_palette_tvd_from_first`),
    평균 색 드리프트(`mean_colour_drift_first_last`), 최대 연속 색 점프
    (`max_mean_colour_jump`). `drift_threshold`가 있으면 초과 시 실패.
  - **측정 가능 vs 선언 전용 변수 분리 표기**: `measurable_variables`
    (`palette_share`, `palette_drift_proxy`, `background_layer_velocity`,
    `parallax_sign`, `parallax_depth_monotonicity`,
    `camera_follow_lagged_correlation`)와 `declaration_only_variables`
    (`style.line_width`, `style.smear_length`, `style.frame_hold`,
    `style.saturation`, `style.anchor_radius_identity_ceiling`,
    `style_anchor_distance`, `camera.axis_side`, `coupling_gain`,
    `transfer_kind`, `lag_frames`, `affect_state`, `generator_compliance`).
  - 색 마스크가 비는 프레임이 있으면 `verdict: human_review`(실패·재생성 지시 아님).
    불일치는 `verdict: vector_layer_proxy_mismatch`. 결과는 verdict/1 +
    `trace_id` echo.
- 단위 테스트: `test_video_check.py`의 `VECTOR PROXIES PASS` 블록(합성 프레임:
  카메라 추종 lag 4 추정, 부호 반대 선언 실패, 팔레트 불일치, 마스크 없음
  human_review, 색 변화 표류 임계 초과, camera_colour 프록시).

## entity_time 프록시 — 시간정지(동결) + 가속 구간 (video_check.py, 2026-12-19)

choreo `timeline_compile`의 `entity_time`(개체별 `rate`·`color`·`release_on_contact`)
대응 프록시. 전부 색 마스크·색 통계 프록시이며 의미 인식도, 생성기 준수 증명도
아니다. 임계값은 전부 **가정값**이며 실측 보정 전에는 확정 기준이 아니다.
색 마스크가 비거나 모호하면(=빈 마스크 또는 `max_mask_share` 초과) `verdict:
human_review`(실패·재생성 지시 아님). 불일치는 `freeze_proxy_mismatch` /
`speed_contrast_mismatch` / `entity_time_proxy_mismatch`.

- **`freeze_proxy(frames, fps=24, protagonist_colour=None, frozen_objects=None,
  freeze_window=None, release_index=None, camera_shift=None, max_shift_px=4,
  freeze_diff_threshold=1.5, saturation_margin=0.0,
  object_step_threshold_px=1.0, release_luma_threshold=12.0,
  release_centroid_limit_px=8.0, tolerance=None, max_mask_share=None,
  trace_id=None)`** — `rate=0.0` 동결 구간 검수:
  - **`freeze_diff`**: 동결 구간 연속 프레임의 **비주인공 마스크 영역**(주인공 +
    접촉 허용 물건 마스크 제외) 평균 채널 절대차. `camera_shift=None | "estimate"
    | [dx, dy] | 전이별 (dx, dy)`로 카메라 이동/시차를 보정한다(`camera_compensation`
    기록, (dx,dy)=전 프레임→현 프레임 화면 콘텐츠 이동량, `a(x,y)` 대비
    `b(x+dx,y+dy)` 정렬). `estimate`는 정수 시프트 탐색(±`max_shift_px`)으로
    마스크 제외 영역 차이를 최소화하는 값을 고른다. `max_compensated_diff`
    > `freeze_diff_threshold`면 불일치. 동결 구간이 1프레임이면 unavailable.
  - **`color_isolation`**: 동결 구간 프레임별 주인공 마스크 평균 채도 vs 배경(보수)
    평균 채도(`(max-min)/max`). `margin > saturation_margin`이어야 통과(탈색 유지).
  - **`frozen_objects`**: `[{name?, colour, contact?}]` 물건별 마스크 중심 이동.
    보정 시프트를 뺀 `intrinsic_steps_px`가 `object_step_threshold_px`를 넘으면
    `moved=true`. `contact` 물건은 이동 허용(주인공과 함께 움직이므로 `freeze_diff`
    영역에서도 제외), 비접촉 동결 물건은 이동하면 `frozen_object_static` 불일치.
  - **`release_continuity`**: `release_index`(해제 첫 프레임)와 마지막 동결 프레임의
    휘도(`0.299R+0.587G+0.114B`) 평균 절대차(`luma_mean_abs_diff` ≤
    `release_luma_threshold`)와 주인공 마스크 중심 점프(≤ `release_centroid_limit_px`).
    탈색은 휘도를 유지한다는 가정 기반 프록시 — 점프 컷이면 휘도차·중심 이동이 커진다.
- **`speed_contrast_proxy(frames, fps=24, protagonist_colour=None,
  other_colours=None, camera_shift=None, max_shift_px=4,
  min_speed_ratio=1.1, faster="protagonist", declared_rates=None,
  tolerance=None, max_mask_share=None, trace_id=None)`** — `rate > 1.0` 가속 구간
  검수. 전이별로 **주인공 마스크 영역 평균 프레임 차분(모션 에너지)** vs **일반
  개체 영역 모션 에너지**를 잰다(`speed_contrast` 블록: `per_transition`,
  `protagonist_motion_energy`, `other_region_motion_energy`, `aggregate_ratio`).
  `other_colours`를 주면 그 색 마스크들을 일반 개체 영역으로 제한하고, 없으면
  주인공 마스크 합집합의 보수를 쓴다(영역 면적 편향 있음 — `other_region_source`
  기록). 예상 빠른 쪽(`faster`: `protagonist` | `others` | `auto`=declared_rates
  비교)이 `min_speed_ratio` 이상 앞서면 통과. 마스크 누락 시 `human_review`.
- **`entity_time_proxy(frames, fps=24, freeze=None, speed_contrast=None,
  trace_id=None)`** — 위 둘을 한 프레임 시퀀스에 묶는 통합 검수.
  `freeze`는 `freeze_proxy` 설정 dict, `speed_contrast`는 `speed_contrast_proxy`
  설정 dict(또는 `True`로 기본값). 판정은 `human_review` > 불일치 > `pass`.
- 단위 테스트: `test_video_check.py`의 `FREEZE/SPEED PROXIES PASS` 블록(합성
  프레임: 동결 통과·해제 연속성, 비접촉 동결 물건 이동 불일치, 접촉 물건 이동 허용,
  카메라 팬 선언/추정 보정, 마스크 누락 human_review, 해제 점프 컷, 채도 분리 실패,
  가속 상대 배속 통과/반대/auto, 통합 검수).
