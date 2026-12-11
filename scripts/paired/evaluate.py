"""Evaluate only the nine audited final policies on the frozen paired cases."""
import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
os.environ.update(JAX_PLATFORMS="cuda",XLA_PYTHON_CLIENT_MEM_FRACTION="0.12",
    XDG_CACHE_HOME=str(ROOT/".cache"),TMPDIR=str(ROOT/".cache/tmp"),
    JAX_COMPILATION_CACHE_DIR=str(ROOT/".cache/paired-jax"),
    XLA_FLAGS="--xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0")
sys.path.insert(0,str(ROOT/"scripts"))
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from brax import envs
from brax.training.acme import running_statistics as stats
from brax.training.agents.ppo import networks
from local_plasticity import PlasticPolicy

def load(path):
    return json.loads(path.read_text())

protocol=load(ROOT/"config/protocol.json")
audit=load(ROOT/"evidence/formal/audit.json")
out=ROOT/"evidence/paired"
out.mkdir(parents=True,exist_ok=True)
cases=protocol["test_cases"]
conditions=protocol["test_conditions"]
friction="floor_sliding_friction_scale"
assert not load(ROOT/"evidence/smoke/perturbations.json")["friction_effective"]
env=envs.get_environment("ant",backend="mjx")
c=load(ROOT/"config/pilot_plastic.json")
scale=jnp.ones(env.observation_size).at[-env.sys.qd_size():].set(c["velocity_scale"])
rule=PlasticPolicy(env.observation_size,c["hidden"],env.action_size,scale,c)
net=networks.make_ppo_networks(env.observation_size,env.action_size,preprocess_observations_fn=stats.normalize)
infer=networks.make_inference_fn(net)
keys=jnp.stack([jax.random.PRNGKey(v["seed"]) for v in cases])
onsets=jnp.array([v["onset"] for v in cases])
advance=jax.vmap(env.step)
reset=jax.jit(jax.vmap(env.reset))
horizon=protocol["environment"]["episode_control_steps"]
dt=float(env.dt)
manifest=[]
for r in audit["runs"]:
    path=ROOT/f"evidence/formal/{r['seed']}/{r['model']}/models/{r['training_steps']}.msgpack"
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha==r["final_model_sha256"]
    manifest.append(dict(model=r["model"],training_seed=r["seed"],checkpoint=str(path.relative_to(ROOT)),sha256=sha))
assert len({(r["model"],r["training_seed"]) for r in manifest})==9
(out/"manifest.json").write_text(json.dumps(dict(checkpoints=manifest,cases=cases,dt=dt,
    conditions=[k for k in conditions if k!=friction],unavailable={friction:"floor 1.0 to 0.5; effective contact friction remained 1.0 in milestone 2"},
    padding="After termination hold pose and x, zero displacement, reward and commands; mark live=false.",
    step_index="zero-based transition; x[t] before action, x[t+1] after action; terminal transition included"),indent=2)+"\n")

def make_simulator(model):
    @jax.jit
    def simulate(params,s0,mask):
        memory=jnp.broadcast_to(rule.reset(params),(len(cases),rule.size)) if model=="plastic" else jnp.zeros(())
        def transition(carry,t):
            s,w,q,x,live=carry
            if model=="ppo":
                cmd=infer(params,deterministic=True)(s.obs,jax.random.PRNGKey(0))[0]
            elif model=="plastic":
                cmd,w=jax.vmap(rule.step,in_axes=(None,0,0))(params,w,s.obs)
            else:
                cmd=jax.vmap(lambda obs:rule.step(params,params,obs,enabled=False)[0])(s.obs)
            ctrl=jnp.where((t>=onsets)[:,None],cmd*mask,cmd)
            new=advance(s,ctrl)
            xyz=jnp.where(live,new.pipeline_state.x.pos[:,0,0],x)
            qnew=jnp.where(live[:,None],new.pipeline_state.q,q)
            done=live & (new.done!=0)
            data=(xyz,qnew,jnp.where(live,new.reward,0),live,done,
                  jnp.where(live[:,None],cmd,0),jnp.where(live[:,None],new.pipeline_state.ctrl,0))
            return (new,w,qnew,xyz,live & ~done),data
        start=(s0,memory,s0.pipeline_state.q,s0.pipeline_state.x.pos[:,0,0],jnp.ones(len(cases),bool))
        return jax.lax.scan(transition,start,jnp.arange(horizon))[1]
    return simulate

simulators={m:make_simulator(m) for m in ("plastic","a","ppo")}
initial=reset(keys)
for row in manifest:
    model,seed=row["model"],row["training_seed"]
    raw=serialization.msgpack_restore((ROOT/row["checkpoint"]).read_bytes())
    if model=="ppo":
        params=(stats.NestedMeanStd(mean=jnp.asarray(raw["0"]["mean"]),std=jnp.asarray(raw["0"]["std"])),
                jax.tree.map(jnp.asarray,raw["1"]))
    else:
        params=jnp.asarray(raw)
    folder=out/str(seed)/model
    folder.mkdir(parents=True,exist_ok=True)
    for condition,spec in conditions.items():
        if condition==friction:
            continue
        dest=folder/(condition+".npz")
        table=folder/(condition+".csv.gz")
        if dest.exists() and table.exists():
            continue
        mask=np.ones(env.action_size,np.float32)
        if isinstance(spec,list):
            mask[spec]=0
        elif condition=="action_scale":
            mask*=spec
        x,q,r,live,done,cmd,ctrl=map(np.asarray,simulators[model](params,initial,jnp.asarray(mask)))
        x=np.concatenate((np.asarray(initial.pipeline_state.x.pos[None,:,0,0]),x))
        q=np.concatenate((np.asarray(initial.pipeline_state.q)[None],q))
        assert all(np.isfinite(a).all() for a in (x,q,r,cmd,ctrl))
        dx=np.diff(x.astype(float),axis=0)
        expected=np.where(np.arange(horizon)[:,None,None]>=np.asarray(onsets)[None,:,None],cmd*mask,cmd)
        np.testing.assert_array_equal(ctrl,expected)
        tmp=dest.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(fh,seeds=[v["seed"] for v in cases],onsets=onsets,dt=dt,x=x,q=q,reward=r,
                live=live,done=done,command=cmd,actuator_control=ctrl)
        tmp.replace(dest)
        tmp=table.with_suffix(".tmp")
        with gzip.open(tmp,"wt",newline="",compresslevel=3) as fh:
            writer=csv.writer(fh)
            writer.writerow(["case_seed","onset","step","x_before","x_after","dx","speed_m_s","reward","live","terminal","perturbation_active"])
            for i,v in enumerate(cases):
                writer.writerows((v["seed"],v["onset"],t,float(x[t,i]),float(x[t+1,i]),dx[t,i],dx[t,i]/dt,
                    float(r[t,i]),int(live[t,i]),int(done[t,i]),int(condition!="normal" and t>=v["onset"] and live[t,i])) for t in range(horizon))
        tmp.replace(table)
    print(seed,model,"6 conditions complete",flush=True)
