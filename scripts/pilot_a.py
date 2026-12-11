"""Normal-only Open_ES pilot. Run from project root inside its venv."""
import argparse
import fcntl
import io
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_MEM_FRACTION="0.12",
    XDG_CACHE_HOME=str(ROOT/".cache"), TMPDIR=str(ROOT/".cache/tmp"),
    JAX_COMPILATION_CACHE_DIR=str(ROOT/".cache/pilot-jax"), MPLCONFIGDIR=str(ROOT/".cache/matplotlib"),
    XLA_FLAGS="--xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0")
import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax import envs
from evosax.algorithms import Open_ES
from flax import serialization
from local_plasticity import PlasticPolicy

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config/pilot_a.json")
args = parser.parse_args()
cfg = json.loads((ROOT/args.config).read_text())
protocol = json.loads((ROOT/"config/protocol.json").read_text())
out = ROOT/"evidence"/cfg.get("resume_output", Path(args.config).stem)
out.mkdir(parents=True, exist_ok=True)
env = envs.get_environment("ant", backend="mjx")
obs, acts, hidden = env.observation_size, env.action_size, cfg["hidden"]
n = cfg["population"]
size = (obs+1)*hidden + (hidden+1)*acts
scale = jnp.ones(obs).at[-env.sys.qd_size():].set(cfg["velocity_scale"])
reset = jax.jit(jax.vmap(env.reset))
advance = jax.vmap(env.step)
def action(w, x):
    a, b = jnp.split(w, [(obs+1)*hidden])
    a, b = a.reshape(obs+1, hidden), b.reshape(hidden+1, acts)
    x = jnp.clip(x*scale, -cfg["observation_clip"], cfg["observation_clip"])
    return cfg.get("output_gain", 1.0)*jnp.tanh(jnp.tanh(x@a[:-1]+a[-1])@b[:-1]+b[-1])

plastic = PlasticPolicy(obs,hidden,acts,scale,cfg) if "plasticity" in cfg else None

@jax.jit
def plastic_rollout(genomes, keys):
    state = jax.vmap(env.reset)(keys)
    start_x = state.pipeline_state.x.pos[:,0,0]
    def body(carry):
        t,s,x,lengths,alive,w = carry
        commands,next_w = jax.vmap(plastic.step)(genomes,w,s.obs)
        new = advance(s,commands)
        return (t+1,new,jnp.where(alive,new.pipeline_state.x.pos[:,0,0],x),
                lengths+alive,alive & (new.done==0),jnp.where(alive[:,None],next_w,w))
    _,_,x,lengths,_,_ = jax.lax.while_loop(
        lambda c: (c[0]<cfg["train_horizon"]) & jnp.any(c[4]),body,
        (0,state,start_x,jnp.zeros(n,jnp.int32),jnp.ones(n,bool),plastic.reset(genomes)))
    return x-start_x,lengths

@jax.jit
def plastic_validation_step(s, genome, w, alive):
    commands, next_w = jax.vmap(plastic.step,in_axes=(None,0,0))(genome,w,s.obs)
    return advance(s,commands), jnp.where(alive[:,None], next_w, w)

@jax.jit
def rollout(weights, keys):
    state = jax.vmap(env.reset)(keys)
    start_x = state.pipeline_state.x.pos[:,0,0]
    def body(carry):
        t, s, x, lengths, alive = carry
        new = advance(s, jax.vmap(action)(weights,s.obs))
        return t+1,new,jnp.where(alive,new.pipeline_state.x.pos[:,0,0],x),lengths+alive,alive & (new.done==0)
    _,_,x,lengths,_ = jax.lax.while_loop(
        lambda c: (c[0]<cfg["train_horizon"]) & jnp.any(c[-1]),body,
        (0,state,start_x,jnp.zeros(n,jnp.int32),jnp.ones(n,bool)))
    return x-start_x,lengths

@jax.jit
def validation_step(s, w):
    return advance(s, jax.vmap(action,in_axes=(None,0))(w,s.obs))

def save(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)

def dump(path, data):
    save(path,(json.dumps(data,allow_nan=False,indent=2)+"\n").encode())

def validation(weights, steps):
    seeds = protocol["validation_seeds"]
    keys = jnp.stack([jax.random.PRNGKey(i) for i in seeds])
    state = reset(keys)
    horizon = protocol["environment"]["episode_control_steps"]
    poses = [np.asarray(state.pipeline_state.q)]
    pos = [np.asarray(state.pipeline_state.x.pos[:,0,0])]
    rewards, done = [], []
    if plastic:
        initial = plastic.reset(weights)
        w = jnp.broadcast_to(initial,(len(seeds),size))
        alive = jnp.ones(len(seeds),bool)
        change = []
        max_step = []
        clip_fraction = []
    for _ in range(horizon):
        if plastic:
            previous = w
            state,w = plastic_validation_step(state,weights,w,alive)
            alive = alive & (state.done==0)
            delta = np.abs(np.asarray(w)-np.asarray(initial))
            change.append(delta.max(axis=1))
            max_step.append(np.max(np.abs(np.asarray(w)-np.asarray(previous)),axis=1))
            clip_fraction.append(np.mean(delta >= cfg["plasticity"]["radius"]-1e-6,axis=1))
        else:
            state = validation_step(state,weights)
        poses.append(np.asarray(state.pipeline_state.q))
        pos.append(np.asarray(state.pipeline_state.x.pos[:,0,0]))
        rewards.append(np.asarray(state.reward))
        done.append(np.asarray(state.done,dtype=bool))
        if np.any(done,axis=0).all():
            break
    ends = np.any(done,axis=0)
    lengths = np.where(ends, np.argmax(done,axis=0)+1, len(done))
    rows = []
    for i,(seed,length) in enumerate(zip(seeds,lengths)):
        dx = float(pos[length][i])-float(pos[0][i])
        rows.append(dict(seed=seed,length=int(length),done=bool(ends[i]),x0=float(pos[0][i]),
            x_end=float(pos[length][i]), dx=dx, speed=dx/(horizon*float(env.dt)),
            reward=float(np.sum(np.array(rewards)[:length,i],dtype=float))))
    speed = np.array([row["speed"] for row in rows])
    order = sorted(range(len(rows)),key=lambda i:(speed[i],seeds[i]))
    mid = order[(len(rows)-1)//2]
    name = f"validation_{steps}"
    # Store all live dynamics, pad terminal tails with the last valid pose and zero reward.
    q = np.stack(poses)
    x = np.stack(pos)
    r = np.stack(rewards)
    for i,length in enumerate(lengths):
        q[length+1:,i] = q[length,i]
        x[length+1:,i] = x[length,i]
        r[length:,i] = 0
    assert np.isfinite(q).all() and np.isfinite(x).all() and np.isfinite(r).all()
    buf = io.BytesIO()
    np.savez_compressed(buf,q=q,x=x,reward=r,seeds=seeds,lengths=lengths,dt=float(env.dt))
    save(out/(name+".npz"),buf.getvalue())
    if plastic:
        drift=np.array(change)
        assert np.isfinite(drift).all() and drift.max()<=cfg["plasticity"]["radius"]+1e-6
        buf=io.BytesIO()
        np.savez_compressed(buf,max_abs_drift=drift,max_abs_update=max_step,clip_fraction=clip_fraction,
                            final_w=np.asarray(w),initial_w=np.asarray(initial),lengths=lengths,seeds=seeds)
        save(out/f"weights_{steps}.npz",buf.getvalue())
    data = dict(training_steps=steps,episodes=rows,mean=float(speed.mean()),sd=float(speed.std(ddof=1)),
        mean_reward=float(np.mean([v["reward"] for v in rows])),median_seed=seeds[mid])
    dump(out/(name+".json"),data)
    print("validation",steps,data["mean"],"sd",data["sd"],flush=True)
    return data

def main():
    lock=(out/".lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    t0=time.monotonic()
    seed=jax.random.PRNGKey(cfg["seed"])
    key, initkey=jax.random.split(seed)
    mean=cfg["initial_weight_std"]*jax.random.normal(initkey,(size,))
    if plastic:
        mean=jnp.concatenate((mean,jnp.asarray(cfg["plasticity"]["initial_coefficients"])))
    alg=Open_ES(n,mean,optimizer=optax.adam(cfg["learning_rate"]),std_schedule=optax.constant_schedule(cfg["search_std"]))
    init=alg.init(initkey,mean,alg.default_params)
    ck=dict(state=init,key=key,steps=0,seconds=0.,history=[])
    path=out/"latest.msgpack"
    if path.exists():
        raw=serialization.msgpack_restore(path.read_bytes())
        ck=dict(raw,state=jax.tree.map(jnp.asarray,serialization.from_state_dict(init,raw["state"])),
                history=[raw["history"][str(i)] for i in range(len(raw["history"]))])
        for generation in ck["history"]:
            for field in ("displacement", "lengths"):
                values = generation[field]
                if isinstance(values, dict):
                    generation[field] = [values[str(i)] for i in range(len(values))]
        if any(isinstance(g["lengths"],dict) for g in json.loads((out/"training.json").read_text())):
            dump(out/"training.json",ck["history"])
    if "resume_after_generation" in cfg:
        boundary = cfg["resume_after_generation"]
        gen = int(ck["state"].generation_counter)
        if gen < boundary:
            raise ValueError("Continuation requires the completed parent checkpoint")
        if gen == boundary:
            ck["state"] = ck["state"].replace(std=jnp.asarray(cfg["search_std"]))
    previous=float(ck["seconds"])
    state,key,steps,history=ck["state"],ck["key"],int(ck["steps"]),ck["history"]
    def persist():
        save(path,serialization.to_bytes(dict(state=state,key=key,steps=steps,seconds=previous+time.monotonic()-t0,history=history)))
    def evaluate():
        val=validation(alg.get_mean(state),steps)
        persist()
        save(out/f"checkpoint_{steps}.msgpack",path.read_bytes())
        record=dict(steps=steps,generation=int(state.generation_counter),seconds=previous+time.monotonic()-t0,
                    speed=val["mean"],threshold=0.5,median_seed=val["median_seed"])
        dump(out/"last_validation.json",record)
        return val["mean"]>=0.5
    previous_validation = out/"last_validation.json"
    boundary_pending = (not previous_validation.exists() or
        json.loads(previous_validation.read_text())["steps"]//100000 < steps//100000 or
        (int(state.generation_counter)==cfg["max_generations"] and
         json.loads(previous_validation.read_text())["steps"]!=steps))
    if boundary_pending:
        evaluate()
    while int(state.generation_counter)<cfg["max_generations"]:
        if (out/"last_validation.json").exists():
            last=json.loads((out/"last_validation.json").read_text())
            if last["speed"]>=0.5:
                break
        key,ask,ep,tell=jax.random.split(key,4)
        pop,state=alg.ask(ask,state,alg.default_params)
        run_population = plastic_rollout if plastic else rollout
        dx,length=run_population(pop,jnp.tile(ep,(n,1)))
        score=np.asarray(dx)
        assert np.isfinite(score).all()
        state,_=alg.tell(tell,pop,-dx,state,alg.default_params)
        old=steps
        steps+=int(np.sum(length))
        gen=int(state.generation_counter)
        history.append(dict(gen=gen,steps=steps,seconds=previous+time.monotonic()-t0,
            displacement=score.tolist(),lengths=np.asarray(length).tolist()))
        persist()
        dump(out/"training.json",history)
        print("generation",gen,"steps",steps,"mean dx",score.mean(),flush=True)
        if steps//100000>old//100000 or gen==cfg["max_generations"]:
            if evaluate():
                break

if __name__=="__main__":
    main()
