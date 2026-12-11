"""Recompute paired normal/perturbed metrics from persisted step records."""
from pathlib import Path
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import numpy as np

root=Path(__file__).resolve().parents[2]
out=root/"evidence/paired"
manifest=json.loads((out/"manifest.json").read_text())
protocol=json.loads((root/"config/protocol.json").read_text())
cases=manifest["cases"]
assert cases==protocol["test_cases"] and len(cases)==20
seeds=[v["seed"] for v in cases]
onsets=np.array([v["onset"] for v in cases])
dt=manifest["dt"]
conditions=manifest["conditions"]
legs=[k for k in conditions if k.endswith("_off")]
assert len(legs)==4 and len(conditions)==6
episodes=[]
cells={}
curve_rows=[]
case_rows=0
init_ref=None
example=None
rel=np.arange(-100,200)
for ck in manifest["checkpoints"]:
    model,train=ck["model"],ck["training_seed"]
    assert hashlib.sha256((root/ck["checkpoint"]).read_bytes()).hexdigest()==ck["sha256"]
    folder=out/str(train)/model
    with np.load(folder/"normal.npz") as z:
        reference={k:z[k] for k in ("x","q","reward","live","done","command","actuator_control")}
    if init_ref is None:
        init_ref=reference["q"][0]
    np.testing.assert_array_equal(reference["q"][0],init_ref)
    for cond in conditions:
        with np.load(folder/(cond+".npz")) as z:
            x,q,r,live,done,cmd,ctrl=[z[k] for k in reference]
            np.testing.assert_array_equal(z["seeds"],seeds)
            np.testing.assert_array_equal(z["onsets"],onsets)
            assert z["dt"]==dt
        dx=np.diff(x.astype(float),axis=0)
        speed=dx/dt
        T,B=live.shape
        assert (T,B)==(1000,20) and np.all(live[0])
        np.testing.assert_array_equal(live[1:],live[:-1]&~done[:-1])
        assert not done[~live].any() and not dx[~live].any() and not r[~live].any()
        mask=np.ones(cmd.shape[-1])
        if cond in legs:
            mask[protocol["test_conditions"][cond]]=0
        if cond=="action_scale":
            mask*=protocol["test_conditions"][cond]
        times=np.arange(T)[:,None]
        active=(cond!="normal") & (times>=onsets) & live
        np.testing.assert_array_equal(ctrl,np.where(active[:,:,None],cmd*mask,cmd))
        # Independent second representation: verify all CSV records including padding.
        table=np.loadtxt(folder/(cond+".csv.gz"),delimiter=",",skiprows=1).reshape(B,T,11)
        for col,target in enumerate([np.broadcast_to(seeds,(T,B)),np.broadcast_to(onsets,(T,B)),
                np.broadcast_to(times,(T,B)),x[:-1],x[1:],dx,speed,r,live,done,active]):
            np.testing.assert_allclose(table[:,:,col].T,target,atol=1e-12,rtol=0)
        case_rows+=T*B
        aligned=np.stack([speed[o+rel,i] for i,o in enumerate(onsets)],axis=1)
        avg=aligned.mean(axis=1)
        for t,v in zip(rel,avg):
            curve_rows.append([train,model,cond,int(t),float(v)])
        pres=[]; posts=[]
        for i,o in enumerate(onsets):
            for key,a in zip(reference,(x,q,r,live,done,cmd,ctrl)):
                end=o+int(key in ("q","x"))
                np.testing.assert_array_equal(a[:end,i],reference[key][:end,i])
            # Direct endpoint displacements separately check integrated recovery-window speeds.
            pre=(float(x[o,i])-float(x[o-100,i]))/(100*dt)
            post=(float(x[o+200,i])-float(x[o,i]))/(200*dt)
            np.testing.assert_allclose([pre,post],[aligned[:100,i].mean(),aligned[100:,i].mean()],atol=1e-12,rtol=0)
            pres.append(pre);posts.append(post)
            episodes.append(dict(model=model,training_seed=train,condition=cond,test_seed=seeds[i],
                onset=int(o),live_steps=int(live[:,i].sum()),alive_at_onset=bool(live[o,i]),
                terminated=bool(done[:,i].any()),pre_speed=pre,post_speed=post,
                full_speed=float(dx[:,i].sum()/(T*dt)),reward=float(r[:,i].sum(dtype=float))))
            if example is None and cond==legs[0] and live[o,i]:
                example=dict(model=model,training_seed=train,condition=cond,test_seed=seeds[i],onset=int(o),
                    x_pre_start=float(x[o-100,i]),x_onset=float(x[o,i]),x_post_end=float(x[o+200,i]),
                    pre_speed=pre,post_speed=post)
        pre=float(np.mean(pres));post=float(np.mean(posts))
        cells[(model,train,cond)]=dict(pre=pre,post=post,retention=post/pre if pre>=0.1 else None,
            term_rate=float(done.any(axis=0).mean()),live_at_onset=int(live[onsets,np.arange(B)].sum()),
            full_speed=float(dx.sum(axis=0).mean()/(T*dt)),reward=float(r.sum(axis=0,dtype=float).mean()),
            post_0_49=float(avg[100:150].mean()),post_50_99=float(avg[150:200].mean()),
            post_100_149=float(avg[200:250].mean()),post_150_199=float(avg[250:300].mean()))
def write_csv(name,fields,records):
    with (out/name).open("w",newline="") as fh:
        w=csv.writer(fh);w.writerow(fields);w.writerows(records)

write_csv("episodes.csv",episodes[0].keys(),[v.values() for v in episodes])
write_csv("recovery_by_seed.csv",["training_seed","model","condition","relative_step","mean_speed_m_s"],curve_rows)
write_csv("metrics_by_seed.csv",["model","training_seed","condition",*next(iter(cells.values()))],
    [[*key,*cell.values()] for key,cell in cells.items()])
def average(values):
    return float(np.mean(values)) if None not in values else None
for model in ("plastic","a","ppo"):
    for seed in protocol["training_seeds"]:
        legs_cell={k:average([cells[model,seed,c][k] for c in legs]) for k in cells[model,seed,legs[0]]}
        cells[model,seed,"legs_equal"]=legs_cell
        cells[model,seed,"available_two_classes"]={k:average([v,cells[model,seed,"action_scale"][k]]) for k,v in legs_cell.items()}
def stats(values):
    return dict(values=values,mean=average(values),
        sd=float(np.std(values,ddof=1)) if None not in values else None)
groups={}
for cond in [*conditions,"legs_equal","available_two_classes"]:
    by_model={}
    for model in ("plastic","a","ppo"):
        by_model[model]={k:stats([cells[model,s,cond][k] for s in protocol["training_seeds"]])
            for k in cells[model,protocol["training_seeds"][0],cond]}
    paired={}
    for k in ("retention","post","post_0_49","post_150_199"):
        paired[k]=stats([x-y if x is not None and y is not None else None
            for x,y in zip(by_model["plastic"][k]["values"],by_model["a"][k]["values"])])
    groups[cond]=dict(models=by_model,plastic_minus_a=paired)
assert len(episodes)==1080 and len(cells)==72 and case_rows==1080000
summary=dict(episodes=len(episodes),scheduled_rows=case_rows,live_steps=sum(v["live_steps"] for v in episodes),
    paired_prefix_exact=True,verified_checkpoints=9,case_seed_count=20,
    complete_three_class_result=None,unavailable=manifest["unavailable"],window_recalculation=example,
    groups=groups)
(out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
for c,g in groups.items():
    print(c,[g["models"][m]["retention"]["mean"] for m in ("plastic","a","ppo")],g["plastic_minus_a"]["retention"])
