"""Render recorded poses for the pre-registered shared median case."""
import csv
import json
import os
import subprocess
from importlib.util import find_spec
from pathlib import Path

os.environ.setdefault("MUJOCO_GL","egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[2]
raw=root/"evidence/paired"
out=root/"results"
out.mkdir(exist_ok=True)
protocol=json.loads((root/"config/protocol.json").read_text())
seed=protocol["training_seeds"][0]
cond="front_left_off"
models=("plastic","a","ppo")
labels=("Plastic","Fixed A","PPO")
rows=[r for r in csv.DictReader((raw/"episodes.csv").open()) if int(r["training_seed"])==seed and r["condition"]==cond]
ranks={}
poses={}; tracks={}
for m in models:
    order=sorted((r for r in rows if r["model"]==m),key=lambda r:(float(r["post_speed"]),int(r["test_seed"])))
    ranks[m]={int(r["test_seed"]):i+1 for i,r in enumerate(order)}
all_cases=sorted(ranks["a"],key=lambda s:(sum(ranks[m][s] for m in models),s))
selected=all_cases[(len(all_cases)-1)//2]
for m in models:
    with np.load(raw/str(seed)/m/(cond+".npz")) as z:
        i=list(z["seeds"]).index(selected)
        poses[m]=z["q"][:,i].copy()
        tracks[m]=z["x"][:,i].copy()
        assert z["onsets"][i]==next(v["onset"] for v in protocol["test_cases"] if v["seed"]==selected)
        dt=float(z["dt"])
onset=next(v["onset"] for v in protocol["test_cases"] if v["seed"]==selected)
manifest=json.loads((raw/"manifest.json").read_text())
selection=dict(training_seed=seed,test_seed=selected,onset=onset,dt=dt,condition=cond,rule=protocol["video"],
    checkpoints=[v for v in manifest["checkpoints"] if v["training_seed"]==seed],
    sorted_cases=[dict(test_seed=s,ranks={m:ranks[m][s] for m in models},
        mean_rank=sum(ranks[m][s] for m in models)/len(models),
        post_speed_m_s={r["model"]:float(r["post_speed"]) for r in rows if int(r["test_seed"])==s}) for s in all_cases])
(out/"video_selection.json").write_text(json.dumps(selection,indent=2)+"\n")
asset=Path(find_spec("brax").origin).parent/"envs/assets/ant.xml"
model=mujoco.MjModel.from_xml_path(str(asset)); data=mujoco.MjData(model)
# The physics plane is infinite; enlarge its display rectangle for long tracks.
extent=max(float(np.abs(q[:,:2]).max()) for q in poses.values())+20
model.geom_size[model.geom("floor").id,:2]=extent
cam=mujoco.MjvCamera(); cam.distance,cam.azimuth,cam.elevation=3.5,105,-18
font=lambda size: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",size)
large,small=font(24),font(18)
w,h=400,260
frames=len(poses["a"]); fps=round(1/dt)
target=out/"front_left_median.mp4"
temp=target.with_suffix(".tmp.mp4")
args=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{3*w}x{h+112}","-r",str(fps),"-i","-","-c:v","libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)]
with mujoco.Renderer(model,height=h,width=w) as renderer, subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
    for t in range(frames):
        im=Image.new("RGB",(3*w,h+112),"#18232d"); d=ImageDraw.Draw(im)
        status="LEFT FRONT OFF" if t>=onset else "NORMAL"
        d.text((12,8),f"Ant  |  train {seed}   test {selected}   |   step {t:04d}   {t*dt:05.2f} s",font=large,fill="white")
        d.text((790,9),f"{status}   |   onset {onset}",font=large,fill="#ffb574" if t>=onset else "#b8dec5")
        for j,m in enumerate(models):
            pose=poses[m][t]
            data.qpos[:]=pose
            mujoco.mj_forward(model,data)
            cam.lookat[:]=[pose[0],pose[1],0.35]
            renderer.update_scene(data,camera=cam)
            im.paste(Image.fromarray(renderer.render()),(j*w,48))
            d.text((j*w+12,h+57),f"{labels[j]}    dx {tracks[m][t]-tracks[m][0]:+.2f} m",font=large,fill="white")
        y=h+95
        d.line((12,y,3*w-12,y),fill="#738594",width=3)
        px=lambda k:12+(3*w-24)*k/(frames-1)
        d.line((12,y,px(t),y),fill="#74bede",width=4)
        d.line((px(onset),y-7,px(onset),y+7),fill="#ffb574",width=3)
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    if enc.wait(): raise RuntimeError("video encoding failed")
temp.replace(target)
