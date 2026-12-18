# framecheck

Post-generation pixel inspection for generated images. framecheck takes a
finished image file and measures it against a declared spec: colour
distribution, pixel identity inside a protected region, OCR text, resolution
and aspect ratio, and mean-colour drift. Every check returns a plain dict
(JSON from the CLI) with the measured values, the threshold used, and a
verdict.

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

All default thresholds are starting assumptions, labelled as such in every
result dict (`*_basis` fields). Tune them per product and record the basis
when you do.

## Usage

Install: `pip install -r requirements.txt` (Pillow only).

### CLI

Each command prints one JSON object. Exit codes: `0` pass / measured,
`1` check failed, `2` usage, I/O, or OCR-unavailable error.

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

## Tests

`python3 test_framecheck.py` — generates its own images with PIL (no
fixtures), 22 checks, ends with `ALL PASS`. Measured on Pillow 10.2.0,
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
