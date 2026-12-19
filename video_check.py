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
