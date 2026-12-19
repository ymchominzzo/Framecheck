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
