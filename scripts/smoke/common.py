import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evidence/smoke"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(XDG_CACHE_HOME=str(ROOT / ".cache"), TMPDIR=str(ROOT / ".cache/tmp"),
                  MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"), JAX_PLATFORMS=os.environ.get("SMOKE_JAX_PLATFORM", "cuda"),
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.12")
import jax
import jax.numpy as jnp
import numpy as np
from brax import envs
from flax import serialization

protocol = json.loads((ROOT / "config/protocol.json").read_text())
env = envs.get_environment("ant", backend=protocol["environment"]["backend"])
reset = jax.jit(env.reset)
step = jax.jit(env.step)


def write(name, data):
    path = OUT / name
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def report(name, data):
    write(name, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def restored(name, template):
    return jax.tree.map(jnp.asarray, serialization.from_bytes(template, (OUT / name).read_bytes()))


def trajectory(policy, seed):
    state = reset(jax.random.PRNGKey(seed))
    rows = []
    for t in range(8):
        action = policy(state.obs)
        state = step(state, action)
        row = dict(t=t, action=np.asarray(action).tolist(), x=float(state.pipeline_state.x.pos[0, 0]),
                   reward=float(state.reward), done=bool(state.done))
        rows.append(row)
        if row["done"]:
            break
    return rows
