"""Video time-axis proxies + measurement->edit inverse suggestions.

Input is an ordered frame sequence (paths or PIL images) with fps.
Extraction from a video file uses ffmpeg if present; absence is reported,
never guessed. Proxies only: flicker (mean-colour jumps), palette drift,
mask centroid trajectory, contact timing series, penetration series.
Identity/drift here is colour-mask drift, not same-person proof.
Thresholds ASSUMED.
"""
from __future__ import annotations
import math, shutil, subprocess, tempfile
from pathlib import Path
from PIL import Image
import framecheck as fc

def extract_frames(video_path, fps=4, out_dir=None):
    if not shutil.which("ffmpeg"):
        return {"available": False, "reason": "ffmpeg not on PATH", "frames": []}
    out = Path(out_dir or tempfile.mkdtemp(prefix="framecheck-"))
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg","-y","-i",str(video_path),"-vf",f"fps={fps}",str(out/"f%05d.png")],
                   check=True, capture_output=True)
    return {"available": True, "fps": fps, "frames": [str(p) for p in sorted(out.glob("f*.png"))]}

def _mean(img):
    px=list(img.getdata()); n=len(px)
    return [sum(p[c] for p in px)/n for c in range(3)]

def video_time_check(frames, fps=24, track_colour=None, contact_colours=None,
                     torso_bbox=None, attack_colour=None,
                     flicker_threshold=25.0, drift_threshold=30.0, trace_id=None):
    imgs=[fc._load_rgb(f) for f in frames]
    if len(imgs)<2: raise ValueError("need >=2 frames")
    means=[_mean(i) for i in imgs]
    jumps=[round(math.dist(means[i],means[i-1]),3) for i in range(1,len(means))]
    flicker=[i+1 for i,j in enumerate(jumps) if j>flicker_threshold]
    drift=round(math.dist(means[0],means[-1]),3)
    out={"check":"video_time","frame_count":len(imgs),"fps":fps,
      "duration_s":round((len(imgs)-1)/fps,4),"mean_colour_jumps":jumps,
      "flicker_frames":flicker,"flicker_threshold":flicker_threshold,
      "palette_drift_first_last":drift,"drift_threshold":drift_threshold,
      "threshold_basis":"assumed starting values, not measured standards",
      "proxy":"colour statistics over time; not semantic identity/contact proof"}
    if track_colour:
        cents=[]
        for im in imgs:
            m=fc.color_mask(im,track_colour); cents.append(m.get("centroid"))
        out["track_centroids"]=cents
        out["track_missing_frames"]=[i for i,c in enumerate(cents) if not c]
        steps=[round(math.dist(cents[i],cents[i-1]),3) for i in range(1,len(cents)) if cents[i] and cents[i-1]]
        out["track_steps_px"]=steps
    if contact_colours:
        series=[]
        for im in imgs:
            r=fc.blade_contact(im,*contact_colours)
            series.append({"contact":r.get("contact"),"min_distance_px":r.get("min_distance_px"),"verdict":r.get("verdict")})
        out["contact_series"]=series
        out["contact_frames"]=[i for i,s in enumerate(series) if s["contact"]]
        out["contact_times_s"]=[round(i/fps,4) for i in out["contact_frames"]]
    if torso_bbox and attack_colour:
        series=[fc.penetration_proxy(im,attack_colour,torso_bbox) for im in imgs]
        out["penetration_series"]=[{"max_depth_px":s.get("max_depth_px"),"verdict":s.get("verdict")} for s in series]
        out["penetration_frames"]=[i for i,s in enumerate(series) if (s.get("max_depth_px") or 0)>0]
    passed=not flicker and drift<=drift_threshold and not out.get("penetration_frames")
    out["passed"]=passed; out["verdict"]="pass" if passed else "video_time_mismatch"
    return fc._with_verdict(out,"video_time",f"flicker={flicker} drift={drift}",trace_id=trace_id)

def inverse_suggestions(result, declared_palette=None, observed_palette=None):
    """Measurement -> edit amount. Suggestions only; human/agent applies.
    Palette: share delta per hex. Flicker/drift/contact/penetration: which
    declared line to change and by how much directionally."""
    sugg=[]
    if declared_palette and observed_palette:
        obs={e["hex"].upper():e["share"] for e in observed_palette}
        for e in declared_palette:
            d=round(e["share"]-obs.get(e["hex"].upper(),0),4)
            if abs(d)>=0.02:
                sugg.append({"target":f"palette {e['hex']} share","delta":d,
                  "action":f"{'increase' if d>0 else 'decrease'} declared share / prompt weight by {abs(d)} (assumed linear response; remeasure)"})
    if result.get("flicker_frames"):
        sugg.append({"target":"timing/cadence","frames":result["flicker_frames"],
          "action":"regenerate only flicker frames or lock seed/reference; do not change whole clip (one-variable rule)"})
    if result.get("penetration_frames"):
        sugg.append({"target":"choreo block timing","frames":result["penetration_frames"],
          "action":"move block earlier / increase step back; re-run choreo penetration lint before regenerating"})
    if result.get("contact_frames")==[] and "contact_series" in result:
        sugg.append({"target":"choreo contact","action":"no contact frame: close distance or extend reach in DSL, re-lint"})
    return {"suggestions":sugg,"loop":{"max_attempts":3,"unit":"frame or clip segment, not whole video",
      "seed_rule":"change exactly one variable per attempt (seed counts as the variable)",
      "stop":"pass, human_review, or max_attempts/cost cap reached -> human decision"},
      "limit":"directional suggestions, assumed response; not guaranteed fix amounts"}

# --- timeline inspection (2026-12-19) ---
# Seam sheet, continuity diff, black/duplicate frames, beat grid.
# PASS meaning is narrowed: only asked variables are judged; unasked
# variables are listed and human-eye confirmation stays separate.
# Thresholds are assumed starting values, not quality standards;
# strong numeric gates invite gaming, so verdicts stay measurements.
def continuity_diff(frames):
    """Mean absolute per-channel pixel difference between consecutive
    frames (0-255 scale). Position-sensitive, unlike mean-colour diff."""
    imgs=[fc._load_rgb(f) for f in frames]
    out=[]
    for i in range(1,len(imgs)):
        a,b=imgs[i-1],imgs[i]
        if a.size!=b.size: b=b.resize(a.size)
        pa,pb=list(a.getdata()),list(b.getdata())
        out.append(round(sum(abs(x[c]-y[c]) for x,y in zip(pa,pb)
                             for c in range(3))/(len(pa)*3),3))
    return out

def black_frames(frames, mean_threshold=0.5):
    imgs=[fc._load_rgb(f) for f in frames]
    return [i for i,im in enumerate(imgs) if sum(_mean(im))/3 <= mean_threshold]

def duplicate_frames(frames, diff_threshold=1.0):
    return [i+1 for i,d in enumerate(continuity_diff(frames)) if d <= diff_threshold]

def beat_grid(bpm, fps, duration_s):
    if bpm<=0 or fps<=0: raise ValueError("bpm/fps must be > 0")
    beat=60.0/bpm; out=[]; t=0.0
    while t <= duration_s+1e-9:
        out.append({"t_s":round(t,4),"frame":round(t*fps)}); t+=beat
    return out

def seam_sheet(frames, indices=None, cols=4, thumb_w=160):
    """Contact sheet of seam frames (PIL Image) + metadata. Human-eye aid,
    not a judgement."""
    from PIL import Image as _Image
    imgs=[fc._load_rgb(f) for f in frames]
    idx=list(indices) if indices is not None else list(range(len(imgs)))
    thumbs=[]
    for i in idx:
        im=imgs[i]; h=max(1,round(im.height*thumb_w/im.width))
        thumbs.append(im.resize((thumb_w,h)))
    rows=(len(thumbs)+cols-1)//cols; th=max(t.height for t in thumbs) if thumbs else 0
    sheet=_Image.new("RGB",(cols*thumb_w,rows*th),(0,0,0))
    for n,t in enumerate(thumbs):
        sheet.paste(t,((n%cols)*thumb_w,(n//cols)*th))
    return {"sheet":sheet,"indices":idx,"cols":cols,
            "note":"seam contact sheet for human eye; not a verdict"}

def timeline_check(frames, fps=24, bpm=None, checklist=None,
                   black_threshold=0.5, duplicate_threshold=1.0,
                   trace_id=None):
    imgs=[fc._load_rgb(f) for f in frames]
    if len(imgs)<2: raise ValueError("need >=2 frames")
    diffs=continuity_diff(imgs)
    out={"check":"timeline","frame_count":len(imgs),"fps":fps,
      "duration_s":round((len(imgs)-1)/fps,4),
      "continuity_diff":diffs,
      "black_frames":black_frames(imgs,black_threshold),
      "duplicate_frames":duplicate_frames(imgs,duplicate_threshold),
      "threshold_basis":"assumed starting values, not measured standards",
      "pass_meaning":"only asked variables judged; numeric pass is not quality",
      "unasked_variables":["identity","emotion","composition intent",
                           "audio","subtitle readability"],
      "human_eye_unconfirmed":True}
    if bpm:
        out["beat_grid"]=beat_grid(bpm,fps,out["duration_s"])
    if checklist is not None:
        out["checklist_segments"]=len(checklist)
    passed=not out["black_frames"]
    out["passed"]=passed
    out["verdict"]="pass_asked_only" if passed else "timeline_mismatch"
    return fc._with_verdict(out,"timeline",
        f"black={out['black_frames']} dup={out['duplicate_frames']}",
        trace_id=trace_id)

# --- vector layer proxies (2026-12-19, design sections 3 / 5.9 / 8.3) ---
# Measurement layer for the style/background/camera vector layers:
#   - camera follow lagged correlation (subject track vs camera-motion proxy)
#   - parallax direction sign + depth monotonicity per background layer
#   - palette share (declared vs observed) + style drift proxy
# Colour-mask + colour-statistics proxies only.  Smear length, line width,
# frame hold, anchor radius identity and coupling gains cannot be measured
# from pixels and are listed as declaration-only variables.
# Thresholds are ASSUMED starting values, not measured standards.
MEASURABLE_VARIABLES = [
    "palette_share",
    "palette_drift_proxy",
    "background_layer_velocity",
    "parallax_sign",
    "parallax_depth_monotonicity",
    "camera_follow_lagged_correlation",
]
DECLARATION_ONLY_VARIABLES = [
    "style.line_width",
    "style.smear_length",
    "style.frame_hold",
    "style.saturation",
    "style.anchor_radius_identity_ceiling",
    "style_anchor_distance",
    "camera.axis_side",
    "coupling_gain",
    "transfer_kind",
    "lag_frames",
    "affect_state (style intensity is not emotion evidence)",
    "generator_compliance",
]
DEFAULT_VECTOR_MAX_LAG = 12


def _centroid_series(imgs, colour, tolerance=fc.DEFAULT_MASK_TOLERANCE):
    """Mask centroid per frame; None when the mask is empty."""
    cents = []
    for im in imgs:
        mask = fc.color_mask(im, colour, tolerance=tolerance)
        cents.append(mask.get("centroid"))
    return cents


def _velocity_series(cents):
    """Per-frame centroid velocity (x, y) in px/frame; None at t=0 or gaps."""
    out = []
    for i in range(len(cents)):
        if i == 0 or cents[i] is None or cents[i - 1] is None:
            out.append(None)
        else:
            out.append((round(cents[i][0] - cents[i - 1][0], 4),
                        round(cents[i][1] - cents[i - 1][1], 4)))
    return out


def _pearson(a, b):
    n = len(a)
    if n < 2:
        return 0.0
    ma = sum(a) / n
    mb = sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 1e-18 or vb <= 1e-18:
        return 0.0
    return cov / math.sqrt(va * vb)


def lagged_correlation(leader, follower, max_lag=DEFAULT_VECTOR_MAX_LAG):
    """Correlation of follower[t] with leader[t - lag], lag 0..max_lag.

    Positive lag means the follower trails the leader (camera follows
    subject).  Best lag maximises |r|; zero-lag is reported separately
    because a lagged/decay coupling has a lower simultaneous correlation.
    Lists must contain numbers (None entries are skipped in pairs).
    """
    leader = list(leader)
    follower = list(follower)
    n = min(len(leader), len(follower))
    pairs0 = [(follower[i], leader[i]) for i in range(n)
              if follower[i] is not None and leader[i] is not None]
    zero = round(_pearson([p[0] for p in pairs0], [p[1] for p in pairs0]), 6)
    best_lag, best_r = 0, zero
    for lag in range(1, max(0, int(max_lag)) + 1):
        pairs = [(follower[i], leader[i - lag]) for i in range(lag, n)
                 if follower[i] is not None and leader[i - lag] is not None]
        if len(pairs) < 3:
            break
        r = _pearson([p[0] for p in pairs], [p[1] for p in pairs])
        if abs(r) > abs(best_r):
            best_lag, best_r = lag, r
    return {"zero_lag_r": zero, "best_lag_frames": best_lag,
            "best_lag_r": round(best_r, 6), "max_lag_searched": int(max_lag),
            "n_frames": n}


def _normalise_bg_layers(background_layers):
    layers = []
    for i, spec in enumerate(background_layers or []):
        if isinstance(spec, str):
            spec = {"colour": spec}
        colour = spec.get("colour", spec.get("color"))
        if colour is None:
            raise ValueError(f"background_layers[{i}] needs a 'colour'")
        layers.append({"name": str(spec.get("name", f"layer_{i}")),
                       "colour": colour,
                       "depth": float(spec.get("depth", i + 1))})
    layers.sort(key=lambda item: item["depth"])
    return layers


def _dist_tvd(a, b):
    buckets = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in buckets)


def vector_layer_proxies(frames, fps=24.0, subject_colour=None,
                         camera_colour=None, background_layers=None,
                         declared_palette=None, camera_direction=None,
                         max_lag_frames=DEFAULT_VECTOR_MAX_LAG,
                         tolerance=None, palette_bits=None,
                         palette_tolerance=None, drift_threshold=None,
                         trace_id=None):
    """Vector layer proxies over an ordered frame sequence.

    frames: paths or PIL images (>=2).
    subject_colour: colour mask tracked as the follow target (subject).
    camera_colour: optional colour mask whose centroid velocity is the
        camera-motion proxy; if omitted, camera proxy = -mean background
        layer velocity (parallax is -camera direction).
    background_layers: [{name?, colour, depth}] parallax layers (near = small
        depth); measured in depth order for sign and monotonicity.
    declared_palette: [{hex, share}] to compare observed palette share.
    camera_direction: +1 camera moves right / -1 left / None (inferred).
    drift_threshold: optional fail threshold for mean-colour drift and
        palette TVD from the first frame.
    Measurable proxies only (see MEASURABLE_VARIABLES); declaration-only
    variables are listed in the result.  Missing masks => human_review.
    """
    imgs = [fc._load_rgb(f) for f in frames]
    if len(imgs) < 2:
        raise ValueError("need >=2 frames")
    if tolerance is None:
        tolerance = fc.DEFAULT_MASK_TOLERANCE
    bits = fc.DEFAULT_QUANTIZE_BITS if palette_bits is None else palette_bits
    pal_tol = (fc.DEFAULT_PALETTE_TOLERANCE if palette_tolerance is None
               else palette_tolerance)

    # ---- palette shares + style drift proxy (colour statistics)
    dists = [fc._distribution(im, bits)[0] for im in imgs]
    tvd_from_first = [round(_dist_tvd(d, dists[0]), 6) for d in dists]
    means = [_mean(im) for im in imgs]
    jumps = [round(math.dist(means[i], means[i - 1]), 3)
             for i in range(1, len(means))]
    mean_drift = round(math.dist(means[0], means[-1]), 3)
    style_drift = {
        "mean_colour_drift_first_last": mean_drift,
        "max_mean_colour_jump": max(jumps) if jumps else 0.0,
        "max_palette_tvd_from_first": max(tvd_from_first),
        "palette_tvd_from_first": tvd_from_first,
        "threshold_basis": "assumed starting values, not measured standards",
        "proxy_note": ("colour-statistics proxy only; smear_length, "
                       "line_width, frame_hold and anchor identity are "
                       "declaration-only variables"),
    }
    palette_out = {"declared": None}
    palette_fail = False
    if declared_palette:
        declared_dist, raw_sum, colorspaces = fc._declared_distribution(
            declared_palette, bits)
        tvd_by_frame = [round(_dist_tvd(d, declared_dist), 6) for d in dists]
        pal_res = fc.palette_check(imgs[0], declared_palette, tolerance=pal_tol,
                                   bits=bits, trace_id=trace_id)
        palette_out = {
            "declared": True,
            "first_frame": {
                "total_variation_distance": pal_res.get("total_variation_distance"),
                "passed": pal_res.get("passed"),
                "observed_top_colours": pal_res.get("observed_top_colours"),
                "declared_palette": pal_res.get("declared_palette"),
            },
            "tvd_by_frame": tvd_by_frame,
            "tvd_mean": round(sum(tvd_by_frame) / len(tvd_by_frame), 6),
            "tvd_max": max(tvd_by_frame),
            "tolerance": pal_tol,
            "share_proxy_note": ("quantised colour distribution proxy; "
                                 "not semantic palette identity"),
        }
        palette_fail = min(tvd_by_frame) > pal_tol
    else:
        pal = fc.extract_palette(imgs[0], top_n=8, bits=bits,
                                 trace_id=trace_id)
        palette_out = {
            "declared": False,
            "first_frame_top_colours": pal.get("top_colours"),
            "share_proxy_note": ("measured shares only; pass declared_palette "
                                 "to compare"),
        }

    # ---- tracks: subject / camera proxy / background layers
    human_reasons = []
    subject_v = None
    if subject_colour:
        subj_cents = _centroid_series(imgs, subject_colour, tolerance=tolerance)
        missing = [i for i, c in enumerate(subj_cents) if c is None]
        if missing:
            human_reasons.append(
                f"subject mask {subject_colour} missing on frames {missing}: "
                "cannot measure subject velocity")
        subject_v = [v[0] if v is not None else None
                     for v in _velocity_series(subj_cents)]

    layers = _normalise_bg_layers(background_layers)
    layer_series = []
    for layer in layers:
        cents = _centroid_series(imgs, layer["colour"], tolerance=tolerance)
        missing = [i for i, c in enumerate(cents) if c is None]
        if missing:
            human_reasons.append(
                f"background layer '{layer['name']}' mask "
                f"{layer['colour']} missing on frames {missing}")
        vx = [v[0] if v is not None else None for v in _velocity_series(cents)]
        vals = [v for v in vx if v is not None]
        layer_series.append({
            **layer,
            "velocity_x": vx,
            "mean_velocity_x": round(sum(vals) / len(vals), 4) if vals else None,
        })

    camera_proxy = None
    camera_proxy_source = None
    if camera_colour:
        cam_cents = _centroid_series(imgs, camera_colour, tolerance=tolerance)
        if any(c is None for c in cam_cents):
            human_reasons.append(
                f"camera mask {camera_colour} missing on some frames")
        camera_proxy = [v[0] if v is not None else None
                        for v in _velocity_series(cam_cents)]
        camera_proxy_source = f"centroid velocity of colour mask {camera_colour}"
    elif layer_series:
        n = len(imgs)
        camera_proxy = []
        for t in range(n):
            vals = [ls["velocity_x"][t] for ls in layer_series
                    if ls["velocity_x"][t] is not None]
            camera_proxy.append(round(-sum(vals) / len(vals), 4) if vals else None)
        camera_proxy_source = ("negative mean background-layer velocity "
                               "(parallax is -camera direction)")

    # ---- camera follow lagged correlation
    if subject_v is not None and camera_proxy is not None:
        camera_follow = lagged_correlation(subject_v, camera_proxy,
                                           max_lag=max_lag_frames)
        camera_follow["leader"] = "subject velocity (px/frame, x)"
        camera_follow["follower"] = "camera-motion proxy: " + camera_proxy_source
        camera_follow["proxy_note"] = ("colour-mask centroid velocities; "
                                       "positive lag = camera trails subject")
    else:
        camera_follow = {
            "available": False,
            "reason": "needs subject_colour and "
                      "camera_colour or background_layers",
        }

    # ---- parallax sign + depth monotonicity
    parallax = {"available": False, "reason": "background_layers not given"}
    parallax_fail = False
    if layer_series:
        if camera_direction is not None:
            direction = 1 if float(camera_direction) > 0 else -1
            direction_source = "declared"
        else:
            vals = [ls["mean_velocity_x"] for ls in layer_series
                    if ls["mean_velocity_x"] is not None]
            mean_v = sum(vals) / len(vals) if vals else 0.0
            direction = (-1 if mean_v > 1e-9 else 1 if mean_v < -1e-9 else None)
            direction_source = "inferred from background motion (opposite sign)"
        eps = 1e-9
        per_layer = []
        sign_ok = True
        for ls in layer_series:
            v = ls["mean_velocity_x"]
            ok = True
            if v is None:
                ok = False
            elif direction is not None and abs(v) > eps:
                ok = (v < 0) if direction > 0 else (v > 0)
            per_layer.append({"name": ls["name"], "depth": ls["depth"],
                              "colour": ls["colour"],
                              "mean_velocity_x": v,
                              "expected_sign": (-1 if direction and direction > 0
                                                else 1 if direction else None),
                              "sign_ok": ok})
            if not ok:
                sign_ok = False
        mags = [abs(ls["mean_velocity_x"]) if ls["mean_velocity_x"] is not None
                else 0.0 for ls in layer_series]
        monotone_ok = all(mags[i] + eps >= mags[i + 1]
                          for i in range(len(mags) - 1))
        # frame-level sign agreement share (frames with all layers measured)
        agree, total = 0, 0
        for t in range(len(imgs)):
            vals = [ls["velocity_x"][t] for ls in layer_series
                    if ls["velocity_x"][t] is not None]
            if not vals:
                continue
            total += 1
            if direction is None:
                agree += 1
            elif direction > 0:
                agree += 1 if all(v <= eps for v in vals) else 0
            else:
                agree += 1 if all(v >= -eps for v in vals) else 0
        parallax = {
            "available": True,
            "camera_direction": direction,
            "camera_direction_source": direction_source,
            "layers": per_layer,
            "depth_order": [ls["name"] for ls in layer_series],
            "sign_ok": sign_ok,
            "monotone_by_depth": monotone_ok,
            "sign_ok_frame_share": round(agree / total, 6) if total else None,
            "proxy_note": ("colour-mask centroid motion per declared layer; "
                           "direction is screen x per frame"),
        }
        parallax_fail = (not sign_ok) or (not monotone_ok)

    drift_fail = False
    if drift_threshold is not None:
        drift_fail = (mean_drift > drift_threshold
                      or max(tvd_from_first) > drift_threshold)

    out = {
        "check": "vector_layer_proxies",
        "frame_count": len(imgs),
        "fps": fps,
        "duration_s": round((len(imgs) - 1) / fps, 4),
        "camera_follow": camera_follow,
        "parallax": parallax,
        "palette": palette_out,
        "style_drift_proxy": style_drift,
        "measurable_variables": list(MEASURABLE_VARIABLES),
        "declaration_only_variables": list(DECLARATION_ONLY_VARIABLES),
        "threshold_basis": "assumed starting values, not measured standards",
        "proxy": ("colour-mask + colour-statistics proxies only; not "
                  "semantic detection and not generator compliance"),
    }

    if human_reasons:
        out.update({"passed": False, "verdict": "human_review"})
        return fc._human_review(out, "vector_layer_proxies",
                                "; ".join(human_reasons), trace_id=trace_id)

    passed = not (palette_fail or parallax_fail or drift_fail)
    out["passed"] = passed
    out["verdict"] = "pass" if passed else "vector_layer_proxy_mismatch"
    extra_lint = []
    if parallax.get("available"):
        extra_lint.append({
            "rule": "parallax_sign", "ok": bool(parallax["sign_ok"]),
            "severity": "error",
            "detail": f"camera direction {parallax['camera_direction']}: "
                      f"sign_ok={parallax['sign_ok']} "
                      f"monotone={parallax['monotone_by_depth']}",
        })
        extra_lint.append({
            "rule": "parallax_depth_monotone",
            "ok": bool(parallax["monotone_by_depth"]),
            "severity": "error", "detail": "|v_near| >= |v_mid| >= |v_far|",
        })
    if palette_out.get("declared"):
        extra_lint.append({
            "rule": "palette_share_proxy", "ok": not palette_fail,
            "severity": "error",
            "detail": f"min TVD {min(palette_out['tvd_by_frame']):.6f} "
                      f"vs tolerance {pal_tol:g}",
        })
    if drift_threshold is not None:
        extra_lint.append({
            "rule": "style_drift_proxy", "ok": not drift_fail,
            "severity": "error",
            "detail": f"mean drift {mean_drift} / max palette TVD "
                      f"{max(tvd_from_first)} vs threshold {drift_threshold:g}",
        })
    detail = (f"parallax_sign={parallax.get('sign_ok')} "
              f"monotone={parallax.get('monotone_by_depth')} "
              f"palette_fail={palette_fail} drift_fail={drift_fail}")
    return fc._with_verdict(out, "vector_layer_proxies", detail,
                            extra_lint=extra_lint, trace_id=trace_id)


# --- entity_time proxies: time-stop freeze + accelerated speed contrast ---
# (2026-12-19, directingskill timeline-spec entity_time consumer)
# Freeze segment (rate 0.0): frozen entities must not move, the
# protagonist stays coloured, only contact objects move, and the first
# release frame continues the frozen pose.  Accelerated segment
# (rate > 1.0 against slower others): the protagonist region must show
# more motion energy than the other-entity region.
# Colour-mask + colour-statistics proxies only; thresholds are ASSUMED
# starting values, not measured standards.
DEFAULT_FREEZE_DIFF_THRESHOLD = 1.5      # mean |Δ| per channel 0-255, assumed
DEFAULT_SATURATION_MARGIN = 0.0          # protagonist sat - background sat
DEFAULT_OBJECT_STEP_THRESHOLD_PX = 1.0   # intrinsic centroid step / frame
DEFAULT_RELEASE_LUMA_THRESHOLD = 12.0    # mean |Δluma| freeze -> release
DEFAULT_RELEASE_CENTROID_LIMIT_PX = 8.0  # protagonist centroid shift at release
DEFAULT_MAX_CAMERA_SHIFT_PX = 4          # integer shift search radius
DEFAULT_MIN_SPEED_RATIO = 1.1            # protagonist / other region energy


def _saturation(rgb):
    mx = max(rgb)
    if mx <= 0:
        return 0.0
    return (mx - min(rgb)) / mx


def _luma(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _mask_index_set(img, colour, tolerance, max_mask_share, name):
    mask = fc.color_mask(img, colour, tolerance=tolerance)
    problem = fc._mask_problem(mask, name, max_mask_share)
    idx = {y * img.width + x for x, y in mask["points"]}
    return {"mask": mask, "indices": idx, "problem": problem}


def _normalise_frozen_objects(frozen_objects):
    objs = []
    for i, spec in enumerate(frozen_objects or []):
        if isinstance(spec, str):
            spec = {"colour": spec}
        if not isinstance(spec, dict):
            raise ValueError(f"frozen_objects[{i}] must be a colour or dict")
        colour = spec.get("colour", spec.get("color"))
        if colour is None:
            raise ValueError(f"frozen_objects[{i}] needs a 'colour'")
        contact = bool(spec.get("contact",
                                spec.get("contact_with_protagonist", False)))
        objs.append({"name": str(spec.get("name", f"object_{i}")),
                     "colour": colour, "contact": contact})
    return objs


def _resolve_shifts(camera_shift, n_transitions, max_shift_px):
    """Return (mode, per-transition (dx, dy) list or None for estimate).

    (dx, dy) is the apparent content motion from frame t-1 to frame t:
    comparing a(x, y) with b(x+dx, y+dy) aligns the pair.  A camera pan
    right moves scene content left, so dx is negative.
    """
    if camera_shift is None:
        return "none", [(0, 0)] * n_transitions
    if isinstance(camera_shift, str):
        if camera_shift == "estimate":
            return "estimate", None
        raise ValueError("camera_shift string must be 'estimate'")
    if isinstance(camera_shift, dict):
        pair = (int(camera_shift.get("dx", 0)),
                int(camera_shift.get("dy", 0)))
        return "declared", [pair] * n_transitions
    seq = list(camera_shift)
    if len(seq) == 2 and all(isinstance(v, (int, float))
                             and not isinstance(v, bool) for v in seq):
        return "declared", [(int(seq[0]), int(seq[1]))] * n_transitions
    pairs = [(int(item[0]), int(item[1])) for item in seq]
    if not pairs:
        pairs = [(0, 0)] * n_transitions
    if len(pairs) < n_transitions:
        pairs += [pairs[-1]] * (n_transitions - len(pairs))
    return "declared", pairs[:n_transitions]


def _pair_diff(a_px, b_px, w, h, dx, dy, exclude_a, exclude_b):
    """Mean |Δ| per channel: a(x, y) vs b(x+dx, y+dy).

    Pixels whose a index is in exclude_a or b index is in exclude_b are
    skipped.  Returns None when the overlap has no countable pixel.
    """
    total = n = 0
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    for y in range(y0, y1):
        base_a = y * w
        base_b = (y + dy) * w + dx
        for x in range(x0, x1):
            ia = base_a + x
            ib = base_b + x
            if ia in exclude_a or ib in exclude_b:
                continue
            pa, pb = a_px[ia], b_px[ib]
            total += (abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])
                      + abs(pa[2] - pb[2]))
            n += 3
    return None if not n else total / n


def _estimate_shift(a_px, b_px, w, h, exclude_a, exclude_b, max_shift):
    """Integer scene-motion shift (dx, dy) minimising the excluded diff."""
    best = (None, 0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            d = _pair_diff(a_px, b_px, w, h, dx, dy, exclude_a, exclude_b)
            if d is None:
                continue
            if best[0] is None or (d, abs(dx) + abs(dy)) < (
                    best[0], abs(best[1]) + abs(best[2])):
                best = (d, dx, dy)
    return (best[1], best[2]) if best[0] is not None else (0, 0)


def _region_pair_energies(a_px, b_px, w, h, dx, dy, mask_a, mask_b,
                          other_a=None, other_b=None):
    """Mean |Δ| per channel inside vs outside the union of two masks.

    A compared pair (a(x,y), b(x+dx,y+dy)) is protagonist-region when
    either side belongs to the mask.  When other_a/other_b masks are
    given, only pixels in those masks count as the other-entity region;
    otherwise the complement of the protagonist masks is used.
    """
    p_sum = p_n = o_sum = o_n = 0
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    for y in range(y0, y1):
        base_a = y * w
        base_b = (y + dy) * w + dx
        for x in range(x0, x1):
            ia = base_a + x
            ib = base_b + x
            pa, pb = a_px[ia], b_px[ib]
            d = abs(pa[0] - pb[0]) + abs(pa[1] - pb[1]) + abs(pa[2] - pb[2])
            if ia in mask_a or ib in mask_b:
                p_sum += d
                p_n += 3
            elif (other_a is None and other_b is None) or (ia in other_a) \
                    or (ib in other_b):
                o_sum += d
                o_n += 3
    return (p_sum / p_n if p_n else None,
            o_sum / o_n if o_n else None)


def freeze_proxy(frames, fps=24.0, protagonist_colour=None,
                 frozen_objects=None, freeze_window=None, release_index=None,
                 camera_shift=None, max_shift_px=DEFAULT_MAX_CAMERA_SHIFT_PX,
                 freeze_diff_threshold=DEFAULT_FREEZE_DIFF_THRESHOLD,
                 saturation_margin=DEFAULT_SATURATION_MARGIN,
                 object_step_threshold_px=DEFAULT_OBJECT_STEP_THRESHOLD_PX,
                 release_luma_threshold=DEFAULT_RELEASE_LUMA_THRESHOLD,
                 release_centroid_limit_px=DEFAULT_RELEASE_CENTROID_LIMIT_PX,
                 tolerance=None, max_mask_share=None, trace_id=None):
    """Time-stop freeze proxies over a frame sequence (entity_time rate 0).

    frames: ordered paths or PIL images (>= 2).  Frames
    [freeze_window[0], freeze_window[1]] (inclusive; default: all, or up to
    release_index-1) are the frozen segment; release_index (optional) is
    the first release frame (rate 1.0, colour full).
    protagonist_colour / frozen_objects are colour masks (for frozen
    objects use the colour as it appears while desaturated).
    camera_shift: None | 'estimate' | [dx, dy] | per-transition pairs —
    compensates camera motion/parallax before the non-protagonist region
    frame diff (freeze_diff); frozen-object centroid steps use the same
    compensation.
    frozen_objects: [{name?, colour, contact?}] — contact objects may move
    with the protagonist (excluded from freeze_diff); non-contact frozen
    objects must stay put.  A missing or ambiguous mask returns
    verdict human_review (not a regeneration call).
    Thresholds are ASSUMED starting values, not measured standards.
    """
    imgs = [fc._load_rgb(f) for f in frames]
    if len(imgs) < 2:
        raise ValueError("need >=2 frames")
    n = len(imgs)
    w, h = imgs[0].size
    for im in imgs:
        if im.size != (w, h):
            raise ValueError("all frames must have the same size")
    tol = fc.DEFAULT_MASK_TOLERANCE if tolerance is None else tolerance
    max_share = (fc.DEFAULT_MAX_MASK_SHARE if max_mask_share is None
                 else max_mask_share)

    if freeze_window is None:
        if release_index is None:
            fs, fe = 0, n - 1
        else:
            fs, fe = 0, int(release_index) - 1
    else:
        if not isinstance(freeze_window, (list, tuple)) \
                or len(freeze_window) != 2:
            raise ValueError("freeze_window must be [first_index, last_index]")
        fs, fe = int(freeze_window[0]), int(freeze_window[1])
    if not (0 <= fs <= fe < n):
        raise ValueError(f"freeze_window {fs}-{fe} outside frames 0..{n - 1}")
    rel = None if release_index is None else int(release_index)
    if rel is not None and not (0 <= rel < n):
        raise ValueError(f"release_index {rel} outside frames 0..{n - 1}")

    px = [list(im.getdata()) for im in imgs]
    out = {
        "check": "freeze_proxy",
        "frame_count": n, "fps": fps,
        "duration_s": round((n - 1) / fps, 4),
        "freeze_window": [fs, fe],
        "release_index": rel,
        "freeze_diff": {"available": False},
        "color_isolation": {"available": False},
        "frozen_objects": {"available": False, "passed": True},
        "release_continuity": {"available": False, "passed": True},
        "thresholds": {
            "freeze_diff_threshold": freeze_diff_threshold,
            "saturation_margin": saturation_margin,
            "object_step_threshold_px": object_step_threshold_px,
            "release_luma_threshold": release_luma_threshold,
            "release_centroid_limit_px": release_centroid_limit_px,
        },
        "threshold_basis": "assumed starting values, not measured standards",
        "proxy": ("colour-mask + colour-statistics proxies only; not "
                  "semantic detection and not generator compliance"),
    }

    human_reasons = []
    prot = {}
    needed = list(range(fs, fe + 1))
    if rel is not None:
        needed.append(rel)
    if protagonist_colour is None:
        human_reasons.append(
            "protagonist_colour is required to separate the protagonist "
            "region from the frozen background")
    else:
        for t in sorted(set(needed)):
            info = _mask_index_set(imgs[t], protagonist_colour, tol,
                                   max_share, "protagonist")
            prot[t] = info
            if info["problem"]:
                human_reasons.append(f"frame {t}: {info['problem']}")

    objs = _normalise_frozen_objects(frozen_objects)
    obj_data = []
    for obj in objs:
        cents, idx_sets = [], []
        for t in range(fs, fe + 1):
            info = _mask_index_set(imgs[t], obj["colour"], tol, max_share,
                                   f"frozen object '{obj['name']}'")
            if info["problem"]:
                human_reasons.append(f"frame {t}: {info['problem']}")
            idx_sets.append(info["indices"])
            cents.append(info["mask"].get("centroid"))
        obj_data.append({**obj, "centroids": cents, "indices": idx_sets})

    if human_reasons:
        out["passed"] = False
        out["verdict"] = "human_review"
        return fc._human_review(out, "freeze_proxy", "; ".join(human_reasons),
                                trace_id=trace_id)

    n_tr = max(0, fe - fs)
    shift_mode, shifts = _resolve_shifts(camera_shift, n_tr,
                                         int(max_shift_px))

    # pixels excluded from freeze_diff: protagonist + contact objects
    excl = {}
    for t in range(fs, fe + 1):
        s = set(prot[t]["indices"])
        for od in obj_data:
            if od["contact"]:
                s |= od["indices"][t - fs]
        excl[t] = s

    resolved_shifts = []
    if n_tr > 0:
        records = []
        for k in range(n_tr):
            ta, tb = fs + k, fs + k + 1
            if shift_mode == "estimate":
                dx, dy = _estimate_shift(px[ta], px[tb], w, h,
                                         excl[ta], excl[tb],
                                         int(max_shift_px))
            else:
                dx, dy = shifts[k]
            raw = _pair_diff(px[ta], px[tb], w, h, 0, 0,
                             excl[ta], excl[tb])
            comp = _pair_diff(px[ta], px[tb], w, h, dx, dy,
                              excl[ta], excl[tb])
            raw = 0.0 if raw is None else round(raw, 4)
            comp = raw if comp is None else round(comp, 4)
            records.append({"from_frame": ta, "to_frame": tb,
                            "mean_abs_diff": raw,
                            "compensated_diff": comp,
                            "camera_shift": [dx, dy]})
            resolved_shifts.append((dx, dy))
        max_comp = max(r["compensated_diff"] for r in records)
        mean_comp = round(sum(r["compensated_diff"] for r in records)
                          / len(records), 4)
        out["freeze_diff"] = {
            "available": True,
            "per_transition": records,
            "max_compensated_diff": max_comp,
            "mean_compensated_diff": mean_comp,
            "threshold": freeze_diff_threshold,
            "camera_compensation": shift_mode,
            "passed": max_comp <= freeze_diff_threshold,
        }
    else:
        out["freeze_diff"] = {
            "available": False,
            "reason": "freeze window has < 2 frames; no frame diff",
            "passed": True,
        }

    # color_isolation: protagonist mask saturation > background saturation
    ci_frames = []
    for t in range(fs, fe + 1):
        idx = prot[t]["indices"]
        sats = [_saturation(c) for c in px[t]]
        p_mean = sum(sats[i] for i in idx) / len(idx)
        bg_n = w * h - len(idx)
        b_mean = (sum(s for i, s in enumerate(sats) if i not in idx) / bg_n
                  if bg_n else 0.0)
        margin = round(p_mean - b_mean, 6)
        ci_frames.append({
            "frame": t,
            "protagonist_saturation": round(p_mean, 6),
            "background_saturation": round(b_mean, 6),
            "margin": margin,
            "ok": bool(margin > saturation_margin),
        })
    ci_passed = all(f["ok"] for f in ci_frames)
    out["color_isolation"] = {
        "available": True,
        "per_frame": ci_frames,
        "min_margin": min(f["margin"] for f in ci_frames),
        "margin_threshold": saturation_margin,
        "passed": ci_passed,
    }

    # frozen objects: only contact objects may move
    obj_results = []
    for od in obj_data:
        cents = od["centroids"]
        steps, intrinsic = [], []
        for k in range(n_tr):
            c0, c1 = cents[k], cents[k + 1]
            if c0 is None or c1 is None:
                continue
            dx, dy = resolved_shifts[k]
            steps.append(round(math.dist(c0, c1), 4))
            intrinsic.append(round(math.hypot((c1[0] - c0[0]) - dx,
                                              (c1[1] - c0[1]) - dy), 4))
        max_intrin = max(intrinsic) if intrinsic else 0.0
        moved = max_intrin > object_step_threshold_px
        ok = True if od["contact"] else (not moved)
        obj_results.append({
            "name": od["name"], "colour": od["colour"],
            "contact_with_protagonist": od["contact"],
            "centroids": cents,
            "steps_px": steps,
            "intrinsic_steps_px": intrinsic,
            "max_intrinsic_step_px": max_intrin,
            "moved": bool(moved),
            "move_allowed": od["contact"],
            "ok": bool(ok),
        })
    out["frozen_objects"] = {
        "available": bool(obj_results),
        "objects": obj_results,
        "step_threshold_px": object_step_threshold_px,
        "passed": all(o["ok"] for o in obj_results),
    }

    # release continuity: first release frame continues the frozen pose
    if rel is None:
        out["release_continuity"] = {
            "available": False, "reason": "release_index not given",
            "passed": True}
    elif rel <= fe:
        out["release_continuity"] = {
            "available": False,
            "reason": "release_index must come after the freeze window",
            "passed": True}
    else:
        luma_diff = sum(abs(_luma(px[fe][i]) - _luma(px[rel][i]))
                        for i in range(w * h)) / (w * h)
        c_last = prot[fe]["mask"].get("centroid")
        c_rel = prot[rel]["mask"].get("centroid")
        prot_shift = (math.dist(c_last, c_rel)
                      if c_last and c_rel else None)
        luma_ok = luma_diff <= release_luma_threshold
        shift_ok = (prot_shift is not None
                    and prot_shift <= release_centroid_limit_px)
        out["release_continuity"] = {
            "available": True,
            "last_freeze_frame": fe, "release_frame": rel,
            "luma_mean_abs_diff": round(luma_diff, 4),
            "luma_threshold": release_luma_threshold,
            "protagonist_centroid_shift_px": (None if prot_shift is None
                                              else round(prot_shift, 4)),
            "centroid_shift_limit_px": release_centroid_limit_px,
            "luma_ok": bool(luma_ok),
            "centroid_ok": bool(shift_ok),
            "passed": bool(luma_ok and shift_ok),
            "note": ("luma continuity proxy (desaturation keeps luma); a "
                     "pose jump cut raises luma diff / centroid shift"),
        }

    fd_ok = out["freeze_diff"].get("passed", True)
    ci_ok = out["color_isolation"].get("passed", True)
    ob_ok = out["frozen_objects"].get("passed", True)
    rc_ok = out["release_continuity"].get("passed", True)
    passed = bool(fd_ok and ci_ok and ob_ok and rc_ok)
    out["passed"] = passed
    out["verdict"] = "pass" if passed else "freeze_proxy_mismatch"
    extra_lint = [
        {"rule": "freeze_diff", "ok": bool(fd_ok), "severity": "error",
         "detail": f"max compensated diff "
                   f"{out['freeze_diff'].get('max_compensated_diff')} vs "
                   f"threshold {freeze_diff_threshold}"},
        {"rule": "color_isolation", "ok": bool(ci_ok),
         "severity": "error",
         "detail": f"min saturation margin "
                   f"{out['color_isolation'].get('min_margin')} vs "
                   f"{saturation_margin}"},
        {"rule": "frozen_object_static", "ok": bool(ob_ok),
         "severity": "error",
         "detail": "non-contact frozen objects must not move"},
        {"rule": "release_continuity", "ok": bool(rc_ok),
         "severity": "error",
         "detail": "release frame must continue the frozen pose (no jump cut)"},
    ]
    detail = (f"freeze_diff={fd_ok} color_isolation={ci_ok} "
              f"frozen_objects={ob_ok} release_continuity={rc_ok}")
    return fc._with_verdict(out, "freeze_proxy", detail,
                            extra_lint=extra_lint, trace_id=trace_id)


def speed_contrast_proxy(frames, fps=24.0, protagonist_colour=None,
                         other_colours=None, camera_shift=None,
                         max_shift_px=DEFAULT_MAX_CAMERA_SHIFT_PX,
                         min_speed_ratio=DEFAULT_MIN_SPEED_RATIO,
                         faster="protagonist", declared_rates=None,
                         tolerance=None, max_mask_share=None, trace_id=None):
    """Accelerated-segment proxy (entity_time rate > 1.0 vs slower others).

    Measures mean per-channel frame diff (motion energy) inside the
    protagonist colour-mask region against the other-entity region, after
    optional camera shift compensation.  other_colours (optional list of
    colours) restricts the other-entity region to declared other-entity
    masks; without it the complement of the two protagonist masks is used
    (area-biased: a tiny protagonist mask can out-average a large
    background).  Passes when the expected faster side leads by at least
    min_speed_ratio on the aggregate mean ratio.  faster: 'protagonist' |
    'others' | 'auto' (auto compares declared_rates {'protagonist': rate,
    'others': rate}).  Missing mask => human_review.  Thresholds ASSUMED.
    """
    imgs = [fc._load_rgb(f) for f in frames]
    if len(imgs) < 2:
        raise ValueError("need >=2 frames")
    n = len(imgs)
    w, h = imgs[0].size
    for im in imgs:
        if im.size != (w, h):
            raise ValueError("all frames must have the same size")
    tol = fc.DEFAULT_MASK_TOLERANCE if tolerance is None else tolerance
    max_share = (fc.DEFAULT_MAX_MASK_SHARE if max_mask_share is None
                 else max_mask_share)
    if faster not in ("protagonist", "others", "auto"):
        raise ValueError("faster must be 'protagonist', 'others' or 'auto'")
    expected = faster
    if expected == "auto":
        dr = declared_rates if isinstance(declared_rates, dict) else {}
        expected = ("others" if float(dr.get("others", 1.0))
                    > float(dr.get("protagonist", 1.0)) else "protagonist")
    if other_colours is not None:
        if isinstance(other_colours, str):
            other_colours = [other_colours]
        other_colours = list(other_colours)

    out = {
        "check": "speed_contrast_proxy",
        "frame_count": n, "fps": fps,
        "duration_s": round((n - 1) / fps, 4),
        "speed_contrast": {"available": False},
        "threshold_basis": "assumed starting values, not measured standards",
        "proxy": ("colour-mask motion-energy proxy only; not semantic "
                  "detection and not generator compliance"),
    }
    px = [list(im.getdata()) for im in imgs]

    human_reasons = []
    prot = []
    if protagonist_colour is None:
        human_reasons.append(
            "protagonist_colour is required to measure the protagonist "
            "region motion energy")
    else:
        for t in range(n):
            info = _mask_index_set(imgs[t], protagonist_colour, tol,
                                   max_share, "protagonist")
            prot.append(info)
            if info["problem"]:
                human_reasons.append(f"frame {t}: {info['problem']}")
    other_sets = None
    if other_colours:
        other_sets = []
        for t in range(n):
            union = set()
            for ci, colour in enumerate(other_colours):
                info = _mask_index_set(imgs[t], colour, tol, max_share,
                                       f"other entity colour[{ci}]")
                if info["problem"]:
                    human_reasons.append(f"frame {t}: {info['problem']}")
                union |= info["indices"]
            other_sets.append(union)
    if human_reasons:
        out["passed"] = False
        out["verdict"] = "human_review"
        return fc._human_review(out, "speed_contrast_proxy",
                                "; ".join(human_reasons),
                                trace_id=trace_id)

    n_tr = n - 1
    shift_mode, shifts = _resolve_shifts(camera_shift, n_tr,
                                         int(max_shift_px))
    per_transition = []
    for k in range(n_tr):
        ta, tb = k, k + 1
        if shift_mode == "estimate":
            ex_a = set(prot[ta]["indices"])
            ex_b = set(prot[tb]["indices"])
            if other_sets is not None:
                ex_a |= other_sets[ta]
                ex_b |= other_sets[tb]
            dx, dy = _estimate_shift(px[ta], px[tb], w, h, ex_a, ex_b,
                                     int(max_shift_px))
        else:
            dx, dy = shifts[k]
        if other_sets is None:
            p_e, o_e = _region_pair_energies(
                px[ta], px[tb], w, h, dx, dy,
                prot[ta]["indices"], prot[tb]["indices"])
        else:
            p_e, o_e = _region_pair_energies(
                px[ta], px[tb], w, h, dx, dy,
                prot[ta]["indices"], prot[tb]["indices"],
                other_sets[ta], other_sets[tb])
        p_r = None if p_e is None else round(p_e, 4)
        o_r = None if o_e is None else round(o_e, 4)
        if p_e is None or o_e is None:
            ratio = None
            p_faster = None
        elif o_e <= 1e-9:
            ratio = None
            p_faster = bool(p_e > 1e-9)
        else:
            ratio = round(p_e / o_e, 4)
            p_faster = bool(ratio > 1.0)
        per_transition.append({
            "from_frame": ta, "to_frame": tb,
            "protagonist_motion_energy": p_r,
            "other_region_motion_energy": o_r,
            "ratio": ratio,
            "protagonist_faster": p_faster,
            "camera_shift": [dx, dy],
        })

    p_vals = [t["protagonist_motion_energy"] for t in per_transition
              if t["protagonist_motion_energy"] is not None]
    o_vals = [t["other_region_motion_energy"] for t in per_transition
              if t["other_region_motion_energy"] is not None]
    mean_p = (round(sum(p_vals) / len(p_vals), 4) if p_vals else None)
    mean_o = (round(sum(o_vals) / len(o_vals), 4) if o_vals else None)
    agg_ratio = None
    if mean_p is not None and mean_o is not None and mean_o > 1e-9:
        agg_ratio = round(mean_p / mean_o, 4)
    if expected == "protagonist":
        if mean_p is None or mean_o is None:
            sc_passed = False
        elif mean_o <= 1e-9:
            sc_passed = mean_p > 1e-9
        else:
            sc_passed = (mean_p / mean_o) >= min_speed_ratio
    else:
        if mean_p is None or mean_o is None:
            sc_passed = False
        elif mean_p <= 1e-9:
            sc_passed = mean_o > 1e-9
        else:
            sc_passed = (mean_p / mean_o) <= 1.0 / min_speed_ratio

    out["speed_contrast"] = {
        "available": True,
        "expected_faster": expected,
        "faster_arg": faster,
        "other_region_source": ("declared other_colours" if other_sets
                                 is not None else
                                 "complement of protagonist mask"),
        "protagonist_motion_energy": mean_p,
        "other_region_motion_energy": mean_o,
        "aggregate_ratio": agg_ratio,
        "min_speed_ratio": min_speed_ratio,
        "camera_compensation": shift_mode,
        "per_transition": per_transition,
        "proxy_note": ("mean |Δ| per channel inside colour-mask regions; "
                       "region areas bias the mean — declare other_colours "
                       "for a like-for-like comparison"),
        "passed": bool(sc_passed),
    }
    out["passed"] = bool(sc_passed)
    out["verdict"] = "pass" if sc_passed else "speed_contrast_mismatch"
    detail = (f"expected_faster={expected} protagonist_energy={mean_p} "
              f"other_energy={mean_o} ratio={agg_ratio} "
              f"min_speed_ratio={min_speed_ratio}")
    extra_lint = [{"rule": "speed_contrast", "ok": bool(sc_passed),
                   "severity": "error", "detail": detail}]
    return fc._with_verdict(out, "speed_contrast_proxy", detail,
                            extra_lint=extra_lint, trace_id=trace_id)


def entity_time_proxy(frames, fps=24.0, freeze=None, speed_contrast=None,
                      trace_id=None):
    """Combined entity_time proxy check (freeze + accelerated segment).

    freeze: config dict for freeze_proxy (or None/False).
    speed_contrast: config dict for speed_contrast_proxy, or True for
    defaults (or None/False).  Runs the requested sub-checks over the same
    frame list; verdicts combine human_review > mismatch > pass.
    """
    if not freeze and not speed_contrast:
        raise ValueError("entity_time_proxy needs freeze and/or speed_contrast")
    sub = {}
    if freeze:
        cfg = dict(freeze) if isinstance(freeze, dict) else {}
        cfg.setdefault("trace_id", trace_id)
        sub["freeze"] = freeze_proxy(frames, fps=fps, **cfg)
    if speed_contrast:
        cfg = (dict(speed_contrast) if isinstance(speed_contrast, dict)
               else {})
        cfg.setdefault("trace_id", trace_id)
        sub["speed_contrast"] = speed_contrast_proxy(frames, fps=fps, **cfg)
    verdicts = [r.get("verdict") for r in sub.values()]
    if "human_review" in verdicts:
        verdict = "human_review"
    elif any(not r.get("passed") for r in sub.values()):
        verdict = "entity_time_proxy_mismatch"
    else:
        verdict = "pass"
    passed = verdict == "pass"
    out = {
        "check": "entity_time_proxy",
        "frame_count": (len(frames) if isinstance(frames, (list, tuple))
                        else None),
        "fps": fps,
        "freeze": sub.get("freeze") or {"available": False},
        "speed_contrast": sub.get("speed_contrast") or {"available": False},
        "passed": passed,
        "verdict": verdict,
        "threshold_basis": "assumed starting values, not measured standards",
        "proxy": ("colour-mask + colour-statistics proxies only; not "
                  "semantic detection and not generator compliance"),
    }
    if verdict == "human_review":
        reason = "; ".join(
            str(r.get("human_review_reason") or r.get("verdict"))
            for r in sub.values() if r.get("verdict") == "human_review")
        out["passed"] = False
        return fc._human_review(out, "entity_time_proxy", reason,
                                trace_id=trace_id)
    extra, seen = [], set()
    for r in sub.values():
        for item in r.get("errors") or r.get("warnings") or []:
            key = (item.get("rule"), item.get("detail"))
            if key not in seen:
                seen.add(key)
                extra.append(item)
    detail = (f"freeze={sub.get('freeze', {}).get('passed')} "
              f"speed_contrast={sub.get('speed_contrast', {}).get('passed')}")
    return fc._with_verdict(out, "entity_time_proxy", detail,
                            extra_lint=extra, trace_id=trace_id)
