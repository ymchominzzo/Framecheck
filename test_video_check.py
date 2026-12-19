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
