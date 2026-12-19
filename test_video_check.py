from PIL import Image, ImageDraw
import video_check as vc
def frame(blade_x, bg=(0,0,0)):
    im=Image.new("RGB",(100,100),bg); d=ImageDraw.Draw(im)
    d.rectangle([blade_x,40,blade_x+9,49],fill=(255,0,0))
    d.rectangle([60,40,69,49],fill=(0,0,255)); return im
frames=[frame(10),frame(30),frame(50)]
r=vc.video_time_check(frames,fps=10,track_colour="#FF0000",contact_colours=("#FF0000","#0000FF"))
assert r["contact_frames"]==[2], r
assert r["contact_times_s"]==[0.2]
assert len(r["track_centroids"])==3
flick=vc.video_time_check([frame(10),frame(10,(255,255,255))],fps=10)
assert flick["flicker_frames"]==[1] and not flick["passed"]
s=vc.inverse_suggestions(r,[{"hex":"#FF0000","share":0.6}],[{"hex":"#FF0000","share":0.4}])
assert s["suggestions"] and s["loop"]["max_attempts"]==3
print("ALL PASS")
# timeline inspection
tl=vc.timeline_check([frame(10),frame(10),frame(30)],fps=10,bpm=300)
assert tl["duplicate_frames"]==[1] and tl["beat_grid"][1]["t_s"]==0.2
assert tl["human_eye_unconfirmed"] and tl["unasked_variables"]
blk=vc.timeline_check([frame(10),frame(10,(0,0,0))],fps=10)
# frame() draws bars, so not fully black; use pure black via PIL
from PIL import Image as _Im
blk2=vc.timeline_check([frame(10),_Im.new("RGB",(100,100),(0,0,0))],fps=10)
assert blk2["black_frames"]==[1] and not blk2["passed"]
sheet=vc.seam_sheet([frame(10),frame(30)],cols=2)
assert sheet["indices"]==[0,1] and sheet["sheet"].width==320
print("TIMELINE PASS")

# --- vector layer proxies (2026-12-19) ---
import framecheck as _fc

def _vector_frame(subj_x, near_x, mid_x, far_x, bg=(128,128,128), size=(120,100)):
    im=Image.new("RGB",size,bg); d=ImageDraw.Draw(im)
    d.rectangle([near_x,0,near_x+7,24],fill=(0,0,255))    # near layer (blue)
    d.rectangle([mid_x,30,mid_x+7,54],fill=(0,255,0))     # mid layer (green)
    d.rectangle([far_x,60,far_x+7,84],fill=(255,255,0))   # far layer (yellow)
    d.rectangle([subj_x,88,subj_x+7,95],fill=(255,0,0))   # subject (red)
    return im

def _vector_sequence(n=48):
    # subject moves right 3px/frame on frames 8..19; background layers move
    # left on frames 12..23 (camera proxy trails subject by 4 frames).
    frames=[]; subj_x=20; near_x=mid_x=far_x=90
    for t in range(n):
        if 8 <= t <= 19: subj_x += 3
        if 12 <= t <= 23:
            near_x -= 3; mid_x -= 2; far_x -= 1
        frames.append(_vector_frame(subj_x, near_x, mid_x, far_x))
    return frames

vframes=_vector_sequence()
layers=[{"name":"near","colour":"#0000FF","depth":0.2},
        {"name":"mid","colour":"#00FF00","depth":0.5},
        {"name":"far","colour":"#FFFF00","depth":0.8}]
pal0=_fc.extract_palette(vframes[0], top_n=8)["top_colours"]
declared=[{"hex":c["hex"],"share":c["share"]} for c in pal0]
vp=vc.vector_layer_proxies(vframes, fps=24, subject_colour="#FF0000",
    background_layers=layers, declared_palette=declared,
    camera_direction=1, max_lag_frames=10)
assert vp["passed"] and vp["verdict"]=="pass", (vp["verdict"], vp.get("errors"))
cf=vp["camera_follow"]
assert cf["best_lag_frames"]==4 and cf["best_lag_r"]>0.99, cf
assert cf["zero_lag_r"] < cf["best_lag_r"], cf
pl=vp["parallax"]
assert pl["available"] and pl["sign_ok"] and pl["monotone_by_depth"], pl
assert [l["name"] for l in pl["layers"]]==["near","mid","far"]
mv=[l["mean_velocity_x"] for l in pl["layers"]]
assert mv[0] < mv[1] < mv[2] < 0, mv
assert vp["palette"]["declared"] and vp["palette"]["tvd_max"] < 0.01
assert vp["style_drift_proxy"]["max_palette_tvd_from_first"] < 0.01
assert "camera_follow_lagged_correlation" in vp["measurable_variables"]
assert "style.smear_length" in vp["declaration_only_variables"]
assert "generator_compliance" in vp["declaration_only_variables"]
assert "trace_id" not in vp

# camera direction declared opposite -> parallax sign fails
bad=vc.vector_layer_proxies(vframes, subject_colour="#FF0000",
    background_layers=layers, camera_direction=-1, max_lag_frames=10)
assert not bad["passed"] and bad["verdict"]=="vector_layer_proxy_mismatch"
assert bad["parallax"]["sign_ok"] is False

# declared palette mismatch -> palette share proxy fails
bad2=vc.vector_layer_proxies(vframes, subject_colour="#FF0000",
    background_layers=layers, declared_palette=[{"hex":"#FF0000","share":1.0}],
    camera_direction=1)
assert not bad2["passed"] and bad2["palette"]["tvd_max"] > 0.15

# missing subject mask -> human_review (not a fail/regenerate verdict)
def _no_subject_frame():
    im=Image.new("RGB",(120,100),(0,0,0)); d=ImageDraw.Draw(im)
    d.rectangle([90,0,97,24],fill=(0,0,255))
    d.rectangle([90,30,97,54],fill=(0,255,0))
    d.rectangle([90,60,97,84],fill=(255,255,0))
    return im
hr=vc.vector_layer_proxies([_no_subject_frame(), _no_subject_frame()],
                           subject_colour="#FF0000", background_layers=layers)
assert hr["verdict"]=="human_review" and not hr["passed"]
assert any(w["rule"]=="human_review_required" for w in hr["warnings"])

# style drift proxy: colour changing over frames crosses drift_threshold
drift_frames=[]
for i in range(12):
    u=i/11.0
    drift_frames.append(Image.new("RGB",(60,60),(int(255*u),0,int(255*(1-u)))))
dr=vc.vector_layer_proxies(drift_frames, drift_threshold=0.5)
assert dr["style_drift_proxy"]["max_palette_tvd_from_first"] > 0.5, dr["style_drift_proxy"]
assert dr["style_drift_proxy"]["mean_colour_drift_first_last"] > 100
assert not dr["passed"] and dr["verdict"]=="vector_layer_proxy_mismatch"
dr_ok=vc.vector_layer_proxies(drift_frames)
assert dr_ok["passed"]  # measured only, no threshold -> no fail

# camera proxy from a dedicated camera_colour mask
cam_frames=[]
# blue bar moves right 3px/frame frames 6..15, red subject same window
for t in range(30):
    im=Image.new("RGB",(120,100),(0,0,0)); d=ImageDraw.Draw(im)
    sx=20 + (max(0, min(t,15)-6+1)*3 if t>=6 else 0)
    cx=20 + (max(0, min(t,15)-6+1)*3 if t>=6 else 0)
    d.rectangle([min(sx,110),10,min(sx,110)+7,20],fill=(255,0,0))
    d.rectangle([min(cx,110),40,min(cx,110)+7,50],fill=(0,0,255))
    cam_frames.append(im)
camres=vc.vector_layer_proxies(cam_frames, subject_colour="#FF0000",
    camera_colour="#0000FF", max_lag_frames=6)
assert camres["camera_follow"]["best_lag_frames"]==0 and camres["camera_follow"]["best_lag_r"]>0.99, camres["camera_follow"]
assert camres["camera_follow"]["follower"].startswith("camera-motion proxy: centroid velocity")
print("VECTOR PROXIES PASS")

# --- entity_time proxies: time-stop freeze + accelerated speed contrast ---
# (2026-12-19) Synthetic frames only; thresholds are assumed values.
W, H = 80, 60
ET_BG, ET_RED, ET_CUP, ET_ORANGE = (100,100,100), (255,0,0), (210,210,210), (255,140,0)

def _et_frame(prot_x, cup_xy=(60,10), cup_col=ET_CUP, bg=ET_BG,
              stripes=False, shift=0):
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
    if stripes:  # textured world background, content moved left by `shift`
        for x in range(-16, W + 16, 16):
            d.rectangle([x - shift, 0, x - shift + 7, H - 1], fill=(140,140,140))
    d.rectangle([prot_x, 30, prot_x + 7, 50], fill=ET_RED)
    cx, cy = cup_xy
    d.rectangle([cx, cy, cx + 9, cy + 9], fill=cup_col)
    return im

# freeze: background/cup static, protagonist moves; release frame same pose
_et_freeze = [_et_frame(10 + 2 * t) for t in range(6)]
_et_release = _et_frame(20, cup_col=ET_ORANGE, bg=(130,100,70))
fr = vc.freeze_proxy(_et_freeze + [_et_release], fps=10,
    protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#D2D2D2"}],
    freeze_window=(0, 5), release_index=6, trace_id="t-freeze")
assert fr["verdict"] == "pass" and fr["passed"], fr.get("errors")
assert fr["trace_id"] == "t-freeze"
assert fr["freeze_diff"]["max_compensated_diff"] <= fr["freeze_diff"]["threshold"]
assert fr["color_isolation"]["passed"] and fr["color_isolation"]["min_margin"] > 0
assert fr["color_isolation"]["per_frame"][0]["protagonist_saturation"] > 0.9
assert fr["frozen_objects"]["passed"]
assert fr["frozen_objects"]["objects"][0]["max_intrinsic_step_px"] == 0.0
assert fr["release_continuity"]["available"] and fr["release_continuity"]["passed"]
assert fr["release_continuity"]["luma_ok"] and fr["release_continuity"]["centroid_ok"]

# non-contact frozen object moves -> mismatch (frozen_object_static + freeze_diff)
_moved = [_et_frame(10 + 2 * t, cup_xy=(60 - (4 if t >= 3 else 0), 10))
          for t in range(6)]
_rel_m = _et_frame(20, cup_xy=(56, 10), cup_col=ET_ORANGE, bg=(130,100,70))
mv = vc.freeze_proxy(_moved + [_rel_m], fps=10,
    protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#D2D2D2"}],
    freeze_window=(0, 5), release_index=6)
assert mv["verdict"] == "freeze_proxy_mismatch" and not mv["passed"]
assert mv["frozen_objects"]["objects"][0]["moved"] is True
assert not mv["frozen_objects"]["objects"][0]["ok"]
assert "frozen_object_static" in {e["rule"] for e in mv["errors"]}

# contact object may move; it is excluded from freeze_diff
_contact = [_et_frame(10 + 2 * t, cup_xy=(60 - 2 * t, 10)) for t in range(6)]
_rel_c = _et_frame(20, cup_xy=(50, 10), cup_col=ET_ORANGE, bg=(130,100,70))
ct = vc.freeze_proxy(_contact + [_rel_c], fps=10,
    protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#D2D2D2", "contact": True}],
    freeze_window=(0, 5), release_index=6)
assert ct["verdict"] == "pass", ct.get("errors")
assert ct["frozen_objects"]["objects"][0]["moved"] is True
assert ct["frozen_objects"]["objects"][0]["move_allowed"] is True
assert ct["freeze_diff"]["max_compensated_diff"] == 0.0

# camera pan: world content (texture + cup) shifts -2px/frame; compensation restores freeze
_pan = [_et_frame(20, cup_xy=(60 - 2 * (t + 1), 10), stripes=True,
                  shift=2 * (t + 1)) for t in range(6)]
_rel_p = _et_frame(20, cup_xy=(60 - 12, 10), cup_col=ET_ORANGE,
                   bg=(125,100,80), stripes=True, shift=12)
_pan_none = vc.freeze_proxy(_pan + [_rel_p], fps=10,
    protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#D2D2D2"}],
    freeze_window=(0, 5), release_index=6)
assert _pan_none["freeze_diff"]["max_compensated_diff"] > _pan_none["freeze_diff"]["threshold"]
assert _pan_none["verdict"] == "freeze_proxy_mismatch"
_pan_decl = vc.freeze_proxy(_pan + [_rel_p], fps=10,
    protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#D2D2D2"}],
    freeze_window=(0, 5), release_index=6, camera_shift=[-2, 0])
assert _pan_decl["verdict"] == "pass", _pan_decl.get("errors")
assert _pan_decl["freeze_diff"]["camera_compensation"] == "declared"
assert _pan_decl["freeze_diff"]["max_compensated_diff"] == 0.0
_pan_est = vc.freeze_proxy(_pan + [_rel_p], fps=10,
    protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#D2D2D2"}],
    freeze_window=(0, 5), release_index=6, camera_shift="estimate")
assert _pan_est["verdict"] == "pass", _pan_est.get("errors")
assert all(t["camera_shift"] == [-2, 0]
           for t in _pan_est["freeze_diff"]["per_transition"])
assert _pan_est["freeze_diff"]["camera_compensation"] == "estimate"

# missing masks -> human_review (not a mismatch / regeneration call)
_blank = [Image.new("RGB", (W, H), (100,100,100)) for _ in range(4)]
hr1 = vc.freeze_proxy(_blank, fps=10, protagonist_colour="#FF0000",
                      freeze_window=(0, 2))
assert hr1["verdict"] == "human_review" and not hr1["passed"]
assert hr1["errors"] == []
assert any(w["rule"] == "human_review_required" for w in hr1["warnings"])
hr2 = vc.freeze_proxy(_et_freeze[:4], fps=10, protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#010203"}],
    freeze_window=(0, 2))
assert hr2["verdict"] == "human_review"
assert "cup" in hr2["human_review_reason"]
hr3 = vc.freeze_proxy(_et_freeze[:4], fps=10, freeze_window=(0, 2))
assert hr3["verdict"] == "human_review"

# release jump cut: protagonist jumps and the frame flashes -> continuity fails
_rel_jump = _et_frame(60, cup_col=ET_ORANGE, bg=(255,255,255))
jc = vc.freeze_proxy(_et_freeze + [_rel_jump], fps=10,
    protagonist_colour="#FF0000",
    frozen_objects=[{"name": "cup", "colour": "#D2D2D2"}],
    freeze_window=(0, 5), release_index=6)
assert jc["verdict"] == "freeze_proxy_mismatch"
assert jc["release_continuity"]["luma_ok"] is False
assert jc["release_continuity"]["centroid_ok"] is False
assert "release_continuity" in {e["rule"] for e in jc["errors"]}

# colour isolation: white protagonist on saturated green background fails
def _low_sat_frame(px):
    im = Image.new("RGB", (W, H), (30,200,30)); d = ImageDraw.Draw(im)
    d.rectangle([px, 30, px + 7, 50], fill=(250,250,250)); return im
ci = vc.freeze_proxy([_low_sat_frame(20) for _ in range(4)], fps=10,
                     protagonist_colour="#FAFAFA", freeze_window=(0, 2))
assert ci["color_isolation"]["passed"] is False
assert ci["color_isolation"]["min_margin"] < 0
assert ci["verdict"] == "freeze_proxy_mismatch"

# speed contrast (accelerated segment, rate > 1.0 vs slower others)
def _speed_frame(t, prot_dx, oth_dx):
    im = Image.new("RGB", (W, H), (100,100,100)); d = ImageDraw.Draw(im)
    d.rectangle([5 + prot_dx * t, 5, 14 + prot_dx * t, 20], fill=(255,0,0))
    d.rectangle([5 + oth_dx * t, 40, 14 + oth_dx * t, 55], fill=(0,0,255))
    return im
_fast = [_speed_frame(t, 4, 1) for t in range(5)]
_slow = [_speed_frame(t, 1, 4) for t in range(5)]
sp = vc.speed_contrast_proxy(_fast, fps=10, protagonist_colour="#FF0000",
    other_colours=["#0000FF"], min_speed_ratio=1.5, trace_id="t-speed")
assert sp["verdict"] == "pass" and sp["passed"], sp.get("errors")
assert sp["speed_contrast"]["aggregate_ratio"] > 1.5
assert sp["speed_contrast"]["other_region_source"] == "declared other_colours"
assert sp["speed_contrast"]["protagonist_motion_energy"] > \
       sp["speed_contrast"]["other_region_motion_energy"]
assert sp["trace_id"] == "t-speed"
sp_bad = vc.speed_contrast_proxy(_slow, fps=10, protagonist_colour="#FF0000",
    other_colours=["#0000FF"], min_speed_ratio=1.5)
assert sp_bad["verdict"] == "speed_contrast_mismatch"
assert "speed_contrast" in {e["rule"] for e in sp_bad["errors"]}
sp_ok = vc.speed_contrast_proxy(_slow, fps=10, protagonist_colour="#FF0000",
    other_colours=["#0000FF"], min_speed_ratio=1.5, faster="others")
assert sp_ok["verdict"] == "pass"
sp_auto = vc.speed_contrast_proxy(_slow, fps=10, protagonist_colour="#FF0000",
    other_colours=["#0000FF"], min_speed_ratio=1.5, faster="auto",
    declared_rates={"protagonist": 0.8, "others": 1.5})
assert sp_auto["verdict"] == "pass"
assert sp_auto["speed_contrast"]["expected_faster"] == "others"
sp_hr = vc.speed_contrast_proxy(_blank[:3], protagonist_colour="#FF0000")
assert sp_hr["verdict"] == "human_review"

# combined entity_time_proxy: freeze + speed sub-checks
et_ok = vc.entity_time_proxy(_fast, fps=10, speed_contrast={
    "protagonist_colour": "#FF0000", "other_colours": ["#0000FF"],
    "min_speed_ratio": 1.5}, trace_id="t-et")
assert et_ok["verdict"] == "pass" and et_ok["passed"]
assert et_ok["freeze"]["available"] is False
assert et_ok["speed_contrast"]["passed"] is True
assert et_ok["trace_id"] == "t-et"
et_hr = vc.entity_time_proxy(_blank[:3], freeze={"protagonist_colour": "#FF0000"})
assert et_hr["verdict"] == "human_review" and not et_hr["passed"]
et_bad = vc.entity_time_proxy(_slow, speed_contrast={
    "protagonist_colour": "#FF0000", "other_colours": ["#0000FF"],
    "min_speed_ratio": 1.5})
assert et_bad["verdict"] == "entity_time_proxy_mismatch"
try:
    vc.entity_time_proxy(_fast)
    raise AssertionError("entity_time_proxy without config must raise")
except ValueError:
    pass
print("FREEZE/SPEED PROXIES PASS")
