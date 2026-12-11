"""Shared normal validation, runtime accounting, and checkpoint utilities."""
import time
START = time.monotonic()
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
os.environ.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_MEM_FRACTION="0.12",
    XDG_CACHE_HOME=str(ROOT/".cache"), TMPDIR=str(ROOT/".cache/tmp"),
    JAX_COMPILATION_CACHE_DIR=str(ROOT/".cache/formal-jax"), MPLCONFIGDIR=str(ROOT/".cache/matplotlib"),
    XLA_FLAGS="--xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0")
import jax
import jax.numpy as jp
import numpy as np
from brax import envs
from flax import serialization


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def dump(path, data):
    save(path,(json.dumps(data,allow_nan=False)+"\n").encode())


budget = load(ROOT/"config/formal_budget.json")
protocol = load(ROOT/"config/protocol.json")
parser = argparse.ArgumentParser()
parser.add_argument("model",choices=budget["order_per_seed"])
parser.add_argument("seed",type=int,choices=budget["training_seeds"])
args = parser.parse_args()
out = ROOT/"evidence/formal"/str(args.seed)/args.model
out.mkdir(parents=True,exist_ok=True)
lock = (out/".lock").open("w")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env = envs.get_environment("ant",backend="mjx")
keys = jp.stack([jax.random.PRNGKey(i) for i in protocol["validation_seeds"]])
reset = jax.jit(jax.vmap(env.reset))
advance = jax.vmap(env.step)
offset = 0.0


def seconds():
    return offset + time.monotonic()-START


def make_validation(policy, init_memory):
    """Policy accepts a batch of observations and episode-local runtime weights."""
    @jax.jit
    def simulate(params):
        s=reset(keys)
        x0=s.pipeline_state.x.pos[:,0,0]
        n=len(keys)
        def body(c):
            t,s,memory,x,reward,length,alive=c
            actions,memory=policy(params,s.obs,memory)
            s=advance(s,actions)
            return (t+1,s,memory,jp.where(alive,s.pipeline_state.x.pos[:,0,0],x),
                reward+jp.where(alive,s.reward,0),length+alive,alive & (s.done==0))
        _,_,_,x,r,length,alive=jax.lax.while_loop(
            lambda c:(c[0]<protocol["environment"]["episode_control_steps"]) & jp.any(c[-1]),
            body,(0,s,init_memory(params,n),x0,jp.zeros(n),jp.zeros(n,jp.int32),jp.ones(n,bool)))
        return x0,x,r,length,alive
    return simulate


def validate(simulate,params,steps):
    x0,x,r,length,alive=map(np.asarray,simulate(params))
    horizon=protocol["environment"]["episode_control_steps"]
    speed=(x.astype(float)-x0.astype(float))/(horizon*float(env.dt))
    rows=[dict(seed=k,x0=float(a),x_end=float(b),speed=float(v),reward=float(y),length=int(l),
               terminated=not bool(h)) for k,a,b,v,y,l,h in zip(protocol["validation_seeds"],x0,x,speed,r,length,alive)]
    data=dict(steps=steps,episodes=rows,mean=float(speed.mean()),sd=float(speed.std(ddof=1)),
        mean_reward=float(r.mean(dtype=float)),validation_steps=int(length.sum()),active_seconds=seconds())
    dump(out/"validation"/f"{steps}.json",data)
    return data


def complete(steps,meta):
    vals=sorted((load(f) for f in (out/"validation").glob("*.json")),key=lambda v:v["steps"])
    first=next((v for v in vals if v["mean"]>=0.5),None)
    assert vals[0]["steps"]==0 and vals[-1]["steps"]==steps
    result=dict(model=args.model,seed=args.seed,training_steps=steps,validation_steps=sum(v["validation_steps"] for v in vals),
        validations=len(vals),threshold_steps=first["steps"] if first else None,
        threshold_seconds=first["active_seconds"] if first else None,final_speed=vals[-1]["mean"],
        final_sd=vals[-1]["sd"],final_reward=vals[-1]["mean_reward"],**meta,active_seconds=seconds())
    dump(out/"complete.json",result)
    print(result,flush=True)
