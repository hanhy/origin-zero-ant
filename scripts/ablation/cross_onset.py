"""Cross onset states and synaptic weights within each checkpoint and test case."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
os.environ.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_MEM_FRACTION="0.12",
                  XLA_FLAGS="--xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0",
                  JAX_COMPILATION_CACHE_DIR=str(ROOT/".cache/paired-jax"))
sys.path.insert(0, str(ROOT/"scripts"))
import jax
import jax.numpy as jnp
import numpy as np
from brax import envs
from flax import serialization
from local_plasticity import PlasticPolicy

def load(path):
    return json.loads((ROOT/path).read_text())

protocol = load("config/protocol.json")
original = load("evidence/paired/manifest.json")
cases = original["cases"]
assert cases == protocol["test_cases"]
seeds = np.array([c["seed"] for c in cases])
onsets = np.array([c["onset"] for c in cases])
batch = len(cases)
env = envs.get_environment("ant",backend="mjx")
dt = float(env.dt)
assert dt == original["dt"]
config = load("config/pilot_plastic.json")
scale = jnp.ones(env.observation_size).at[-env.sys.qd_size():].set(config["velocity_scale"])
rule = PlasticPolicy(env.observation_size,config["hidden"],env.action_size,scale,config)
act = jax.vmap(rule.step,in_axes=(None,0,0))
advance = jax.vmap(env.step)
initial = jax.jit(jax.vmap(env.reset))(jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds]))
rows = [c for c in original["checkpoints"] if c["model"]=="plastic"]
assert len(rows)==3 and len(cases)==20 and len(original["conditions"])==6
base = ROOT/"evidence/ablation"
base.mkdir(exist_ok=True)
@jax.jit
def prefix(params,enabled):
    # Stop each lane at its own onset; preserve every dynamic leaf of the Brax state.
    w=jnp.broadcast_to(rule.reset(params),(batch,rule.size))
    x=initial.pipeline_state.x.pos[:,0,0]
    def step(carry,t):
        s,w,x,alive,xpre=carry
        active=t<onsets
        cmd,wnew=act(params,w,s.obs)
        snew=advance(s,cmd)
        def select(new,old):
            return jnp.where(active.reshape((batch,)+(1,)*(old.ndim-1)),new,old)
        body=jax.tree.map(select,snew,s)
        return (body,jnp.where((active & alive & enabled)[:,None],wnew,w),jnp.where(active & alive,snew.pipeline_state.x.pos[:,0,0],x),
                alive & ~(active & (snew.done!=0)),jnp.where(t==onsets-100,x,xpre)),None
    return jax.lax.scan(step,(initial,w,x,jnp.ones(batch,bool),x),jnp.arange(int(onsets.max())))[0]

@jax.jit
def suffix(params,start,mask,enabled):
    s,w,x,alive,_=start
    def step(carry,_):
        s,w,x,alive=carry
        cmd,wnew=act(params,w,s.obs)
        snew=advance(s,cmd*mask)
        xnew=jnp.where(alive,snew.pipeline_state.x.pos[:,0,0],x)
        weights=jnp.where(enabled,wnew,w)
        return (snew,weights,xnew,alive & (snew.done==0)),(xnew,alive,cmd)
    end,trace=jax.lax.scan(step,(s,w,x,alive),None,length=200)
    return trace,end[1]

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--leg", choices=["left", "right"], default="left")
leg=parser.parse_args().leg
cond=f"front_{leg}_off"
out=Path(tempfile.mkdtemp(prefix=f"cross-{leg}-front-",dir=base))
print(out,flush=True)
reference=base/"freeze-slix4hc2"
reset_reference=base/"from-reset-6okgsj51"
for prev in (reference,reset_reference):
    meta=json.loads((prev/"protocol.json").read_text())
    assert meta["checkpoints"]==rows and meta["cases"]==cases and meta["dt"]==dt
mask=np.ones(env.action_size,np.float32)
mask[protocol["test_conditions"][cond]]=0
(out/"protocol.json").write_text(json.dumps(dict(checkpoints=rows,cases=cases,dt=dt,condition=cond,
    post_steps=200,actuator_mask=mask.tolist(),references=[reference.name,reset_reference.name],
    donor="last live transition update if terminated before onset; no learning on padding",
    estimand="all paired episodes; hold terminal position, no revival; both-alive subset as sensitivity",
    decomposition="weight and state effects averaged over both levels of the other factor; difference-in-differences reported separately"),indent=2))
records=[]
for ck in rows:
    seed=ck["training_seed"]
    raw=(ROOT/ck["checkpoint"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ck["sha256"]
    params=jnp.asarray(serialization.msgpack_restore(raw))
    baseline=prefix(params,False)
    adapted=prefix(params,True)
    alive=np.asarray(adapted[3])
    np.testing.assert_array_equal(baseline[1],np.broadcast_to(np.asarray(rule.reset(params)),(batch,rule.size)))
    with np.load(reference/str(seed)/"fork.npz") as old:
        np.testing.assert_array_equal(alive,old["alive"])
        np.testing.assert_array_equal(adapted[1][alive],old["weights"][alive])
        np.testing.assert_array_equal(adapted[2],old["x"])
    payload=dict(test_seeds=seeds,onsets=onsets)
    speeds={}
    for sn,state in (("initial",baseline),("adapted",adapted)):
        for key,value in zip(("q","qd","obs","x","alive","weights"),(state[0].pipeline_state.q,state[0].pipeline_state.qd,state[0].obs,state[2],state[3],state[1])):
            payload[f"{sn}_{key}"]=np.asarray(value)
        for wn,weights in (("initial",baseline[1]),("learned",adapted[1])):
            tag=f"{sn}_{wn}"
            start=(state[0],weights,*state[2:])
            (x,live,cmd),final=suffix(params,start,jnp.asarray(mask),False)
            np.testing.assert_array_equal(final,weights)
            x,live=np.asarray(x),np.asarray(live)
            assert np.isfinite(x).all()
            if tag=="initial_initial":
                with np.load(reset_reference/str(seed)/(cond+".npz")) as old:
                    idx=onsets+np.arange(200)[:,None]
                    np.testing.assert_array_equal(x,old["x"][idx+1,np.arange(batch)])
                    np.testing.assert_array_equal(live,old["live"][idx,np.arange(batch)])
            if tag=="adapted_learned":
                with np.load(reference/str(seed)/(cond+".npz")) as old:
                    np.testing.assert_array_equal(x,old["x_freeze"])
                    np.testing.assert_array_equal(live,old["live_freeze"])
            payload[tag+"_x"]=x
            payload[tag+"_live"]=live
            speeds[tag]=(x[-1].astype(float)-np.asarray(state[2],dtype=float))/(200*dt)
    np.savez_compressed(out/f"{seed}.npz",**payload)
    for i,test in enumerate(seeds):
        records.append(dict(seed=seed,test_seed=test,onset=onsets[i],initial_alive=int(baseline[3][i]),
                            adapted_alive=int(alive[i]),**{k:y[i] for k,y in speeds.items()}))
    print(seed,"matched both diagonal trajectories",flush=True)
with (out/"episodes.csv").open("w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
