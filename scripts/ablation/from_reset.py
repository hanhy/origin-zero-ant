"""Compare two archived fork branches with a third policy frozen from reset."""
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
advance = jax.vmap(env.step)
initial = jax.jit(jax.vmap(env.reset))(jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds]))
rows = [c for c in original["checkpoints"] if c["model"]=="plastic"]
assert len(rows)==3 and len(cases)==20 and len(original["conditions"])==6
base = ROOT/"evidence/ablation"
base.mkdir(exist_ok=True)
prior = base/"freeze-slix4hc2"
out = Path(tempfile.mkdtemp(prefix="from-reset-",dir=base))
print(out,flush=True)
meta=json.loads((prior/"protocol.json").read_text())
assert meta["checkpoints"]==rows and meta["cases"]==cases and meta["dt"]==dt
assert meta["conditions"]==original["conditions"] and (meta["pre_steps"],meta["post_steps"])==(100,200)
meta.update(previous_run=prior.name,groups=["continue","freeze_at_onset","freeze_from_reset"],
            comparison="within-seed paired contrast freeze_at_onset minus freeze_from_reset; each branch uses its own pre speed")
(out/"protocol.json").write_text(json.dumps(meta,indent=2)+"\n")
with (prior/"episodes.csv").open() as f:
    previous={(int(r["training_seed"]),r["condition"],int(r["test_seed"])):r for r in csv.DictReader(f)}
assert len(previous)==360
@jax.jit
def simulate(params,s0,mask,enabled):
    # Use the same batched per-episode forward path as the original fork.
    weights=jnp.broadcast_to(rule.reset(params),(batch,rule.size))
    def step(carry,t):
        s,x,alive,w=carry
        cmd,candidate=jax.vmap(rule.step,in_axes=(None,0,0))(params,w,s.obs)
        ctrl=jnp.where((t>=onsets)[:,None],cmd*mask,cmd)
        new=advance(s,ctrl)
        pos=jnp.where(alive,new.pipeline_state.x.pos[:,0,0],x)
        return (new,pos,alive & (new.done==0),jnp.where(enabled,candidate,w)),(pos,alive,jnp.where(alive[:,None],cmd,0))
    end,trace=jax.lax.scan(step,(s0,s0.pipeline_state.x.pos[:,0,0],jnp.ones(batch,bool),weights),
                        jnp.arange(int(onsets.max())+200))
    return trace,end[-1]
def write(name,fields,items):
    with (out/name).open("w",newline="") as f:
        writer=csv.writer(f); writer.writerow(fields.split());writer.writerows(items)
episodes=[]; cells=[]; ii=np.arange(batch)
for ck in rows:
    seed=ck["training_seed"]
    raw=(ROOT/ck["checkpoint"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ck["sha256"]
    params=jnp.asarray(serialization.msgpack_restore(raw))
    folder=out/str(seed);folder.mkdir()
    with np.load(prior/str(seed)/"fork.npz") as fork:
        np.testing.assert_array_equal(fork["seeds"],seeds)
        np.testing.assert_array_equal(fork["onsets"],onsets)
        xp=fork["x"].astype(float)
        pre=(xp-fork["x_pre_start"])/(100*dt)
    normal_x=None
    for cond in original["conditions"]:
        mask=np.ones(env.action_size,np.float32)
        spec=protocol["test_conditions"][cond]
        if isinstance(spec,list): mask[spec]=0
        elif cond=="action_scale": mask*=spec
        trace,end_weights=simulate(params,initial,jnp.asarray(mask),False)
        np.testing.assert_array_equal(end_weights,np.broadcast_to(np.asarray(rule.reset(params)),(batch,rule.size)))
        x,live,cmd=map(np.asarray,trace)
        x=np.vstack([np.asarray(initial.pipeline_state.x.pos[None,:,0,0]),x])
        assert np.isfinite(x).all() and np.isfinite(cmd).all()
        if cond=="normal": normal_x=x
        for i,o in enumerate(onsets):
            np.testing.assert_array_equal(x[:o+1,i],normal_x[:o+1,i])
        with np.load(ROOT/f"evidence/paired/{seed}/plastic/{cond}.npz") as ref:
            np.testing.assert_array_equal(initial.pipeline_state.q,ref["q"][0])
            np.testing.assert_array_equal(cmd[0],ref["command"][0])
        history=prior/str(seed)/(cond+".npz")
        with np.load(history) as old:
            cont=(old["x_continue"][-1].astype(float)-xp)/(200*dt)
            frozen=(old["x_freeze"][-1].astype(float)-xp)/(200*dt)
        pre0=(x[onsets,ii].astype(float)-x[onsets-100,ii])/(100*dt)
        post0=(x[onsets+200,ii].astype(float)-x[onsets,ii])/(200*dt)
        np.savez_compressed(folder/(cond+".npz"),seeds=seeds,onsets=onsets,x=x,live=live,dt=dt)
        for i,s in enumerate(seeds):
            r=previous[seed,cond,s]
            assert int(r["onset"])==onsets[i]
            np.testing.assert_array_equal([pre[i],cont[i],frozen[i]],[float(r[k]) for k in ("pre_speed","continue_speed","freeze_speed")])
            episodes.append([seed,cond,s,onsets[i],pre[i],cont[i],frozen[i],pre0[i],post0[i]])
        for group,b,a in [("continue",pre,cont),("freeze_at_onset",pre,frozen),("freeze_from_reset",pre0,post0)]:
            cells.append([seed,cond,group,b.mean(),a.mean(),a.mean()/b.mean() if b.mean()>=0.1 else None])
    print(seed,"verified",flush=True)
write("episodes.csv","seed condition test_seed onset updating_pre continue_post onset_freeze_post reset_freeze_pre reset_freeze_post",episodes)
write("by_seed.csv","seed condition group pre post retention",cells)
print(len(episodes),"triplets",flush=True)
