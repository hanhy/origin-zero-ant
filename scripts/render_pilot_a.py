"""Render the recorded lower-median validation episode, without rolling it out again."""
import json
import sys
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
from importlib.util import find_spec
import mujoco
import numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
out = root/"evidence"/(sys.argv[1] if len(sys.argv)>1 else "pilot_a")
last = json.loads((out/"last_validation.json").read_text())
name = f"validation_{last['steps']}"
result = json.loads((out/(name+".json")).read_text())
track = np.load(out/(name+".npz"))
i = list(track["seeds"]).index(result["median_seed"])
length = int(track["lengths"][i])
poses = track["q"][:length+1,i]
dt = float(track["dt"])
asset = Path(find_spec("brax").origin).parent/"envs/assets/ant.xml"
model = mujoco.MjModel.from_xml_path(str(asset))
data = mujoco.MjData(model)
feet = [model.geom(n).id for n in ("left_foot_geom","right_foot_geom","third_foot_geom","fourth_foot_geom")]
camera = mujoco.MjvCamera()
camera.distance, camera.azimuth, camera.elevation = 3.5, 105, -18
w,h = 480,320
images,clearance,foot_x = [],[],[]
frame_ids = np.linspace(length//2,min(length,length//2+14),8,dtype=int)
policy_label = "Plastic" if out.name.startswith("pilot_plastic") else "Fixed A"
video = out/"median_replay.mp4"
args = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}",
        "-r",str(round(1/dt)),"-i","-","-c:v","libx264","-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(video)]
with mujoco.Renderer(model,height=h,width=w) as renderer, subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
    for t,pose in enumerate(poses):
        data.qpos[:]=pose
        mujoco.mj_forward(model,data)
        clearance.append((data.geom_xpos[feet,2]-model.geom_size[feet,0]).tolist())
        foot_x.append(data.geom_xpos[feet,0].tolist())
        camera.lookat[:]=[pose[0],pose[1],0.35]
        renderer.update_scene(data,camera=camera)
        im = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(im)
        draw.rectangle((0,0,w,26),fill="#18252e")
        draw.text((8,6),f"{policy_label} | seed {result['median_seed']} | t {t*dt:5.2f} s | dx {pose[0]-poses[0,0]:6.2f} m",fill="white")
        encoder.stdin.write(im.tobytes())
        if t in frame_ids:
            images.append(im.resize((300,200)))
    encoder.stdin.close()
    if encoder.wait()!=0:
        raise RuntimeError("ffmpeg failed")
sheet=Image.new("RGB",(1200,400))
for j,im in enumerate(images):
    sheet.paste(im,(j%4*300,j//4*200))
sheet.save(out/"gait_frames.jpg")
# Count complete excursions from near-floor (<2 cm) to lifted (>5 cm) and back.
low=np.array(clearance)
counts=[]
for col in low.T:
    near=False
    lifted=False
    count=0
    for z in col:
        if z<0.02:
            count+=int(lifted)
            near,lifted=True,False
        elif near and z>0.05:
            lifted=True
    counts.append(count)
summary=dict(seed=result["median_seed"],frames=len(poses),duration_sim_s=length*dt,
    displacement_m=float(poses[-1,0]-poses[0,0]),foot_order=["front_left","front_right","back_left","back_right"],
    completed_lifts=counts,thresholds_m=[0.02,0.05],
    quarter_displacements_m=np.diff(poses[np.linspace(0,length,5,dtype=int),0]).tolist())
(out/"replay.json").write_text(json.dumps(summary,indent=2)+"\n")
np.savez_compressed(out/"replay_feet.npz",clearance_m=clearance,x_m=foot_x)
print(summary)
