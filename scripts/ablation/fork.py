"""Fork each test episode immediately before its scheduled switch."""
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
out = Path(tempfile.mkdtemp(prefix="freeze-",dir=base))
print(out,flush=True)
def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
save("protocol.json",dict(checkpoints=rows,cases=cases,conditions=original["conditions"],dt=dt,
     pre_steps=100,post_steps=200,comparison="continue minus freeze at onset; same shared state and weights",
     retention="mean post / mean pre within training seed, missing if pre < 0.1 m/s",
     unavailable=original["unavailable"]))

@jax.jit
def prefix(params):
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
        return (body,select(wnew,w),jnp.where(active & alive,snew.pipeline_state.x.pos[:,0,0],x),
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

episodes=[]
cells=[]
for ck in rows:
    raw=(ROOT/ck["checkpoint"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ck["sha256"]
    params=jnp.asarray(serialization.msgpack_restore(raw))
    start=prefix(params)
    x0,xpre=map(lambda v:np.asarray(v,dtype=float),(start[2],start[4]))
    pre=(x0-xpre)/(100*dt)
    seed=ck["training_seed"]
    folder=out/str(seed)
    folder.mkdir()
    np.savez_compressed(folder/"fork.npz",seeds=seeds,onsets=onsets,x=x0,x_pre_start=xpre,
                        alive=start[3],weights=start[1],q=start[0].pipeline_state.q,obs=start[0].obs)
    for condition in original["conditions"]:
        mask=np.ones(env.action_size,np.float32)
        spec=protocol["test_conditions"][condition]
        if isinstance(spec,list): mask[spec]=0
        elif condition=="action_scale": mask*=spec
        branches={}
        for name,enabled in (("continue",True),("freeze",False)):
            (x,live,cmd),weights=suffix(params,start,jnp.asarray(mask),enabled)
            if not enabled: np.testing.assert_array_equal(weights,start[1])
            branches[name]=(np.asarray(x),np.asarray(live),np.asarray(cmd[0]))
        xc,lc,cc=branches["continue"]; xf,lf,cf=branches["freeze"]
        np.testing.assert_array_equal(cc,cf)
        np.testing.assert_array_equal(xc[0],xf[0])
        with np.load(ROOT/f"evidence/paired/{seed}/plastic/{condition}.npz") as ref:
            ii=np.arange(batch)
            np.testing.assert_array_equal(x0,ref["x"][onsets,ii])
            np.testing.assert_array_equal(xpre,ref["x"][onsets-100,ii])
            np.testing.assert_array_equal(xc,ref["x"][onsets+np.arange(1,201)[:,None],ii])
            np.testing.assert_array_equal(lc,ref["live"][onsets+np.arange(200)[:,None],ii])
        np.savez_compressed(folder/(condition+".npz"),x_continue=xc,x_freeze=xf,
                            live_continue=lc,live_freeze=lf,first_action=cc)
        pc=(xc[-1].astype(float)-x0)/(200*dt)
        pf=(xf[-1].astype(float)-x0)/(200*dt)
        for i,test_seed in enumerate(seeds):
            episodes.append([seed,condition,test_seed,onsets[i],pre[i],pc[i],pf[i],pc[i]-pf[i]])
        denom=pre.mean()
        assert denom>=0.1
        cells.append([seed,condition,denom,pc.mean(),pf.mean(),(pc-pf).mean(),
                      pc.mean()/denom,pf.mean()/denom,(pc-pf).mean()/denom])
    print(seed,"verified",flush=True)
for name,fields,data in [
    ("episodes","training_seed condition test_seed onset pre_speed continue_speed freeze_speed delta_speed",episodes),
    ("by_seed","training_seed condition pre_speed continue_speed freeze_speed delta_speed continue_retention freeze_retention delta_retention",cells)]:
    with (out/(name+".csv")).open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(fields.split());writer.writerows(data)
print("PASS",len(episodes),"pairs",flush=True)
