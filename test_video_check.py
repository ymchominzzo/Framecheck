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
