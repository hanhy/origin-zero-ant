"""Non-training GPU acceptance probe. Run inside the project venv."""
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time

root = Path.cwd()
for key, value in {
    "XDG_CACHE_HOME": root / ".cache", "TMPDIR": root / ".cache/tmp",
    "JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.12",
    "MPLCONFIGDIR": root / ".cache/matplotlib",
}.items():
    os.environ[key] = str(value)
(root / ".cache/tmp").mkdir(parents=True, exist_ok=True)


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True).strip()


total = int(smi("--id=0", "--query-gpu=memory.total"))
samples = []
stop = threading.Event()


def sample():
    while not stop.is_set():
        rows = smi("--id=0", "--query-compute-apps=pid,used_gpu_memory")
        for row in rows.splitlines():
            pid, memory = row.split(",")
            if int(pid) == os.getpid():
                samples.append(int(memory))
        stop.wait(0.1)


thread = threading.Thread(target=sample, daemon=True)
thread.start()
import jax
import jax.numpy as jp
import numpy as np
from brax import envs
from brax.training.agents.ppo import train as ppo
from evosax import algorithms

env = envs.get_environment("ant", backend="mjx")
batch = 32
keys = jax.random.split(jax.random.key(73991), batch)
action = jp.zeros((batch, env.action_size))
reset = jax.jit(jax.vmap(env.reset))
step = jax.jit(jax.vmap(env.step))


def timed(fn, *args):
    start = time.perf_counter()
    result = jax.block_until_ready(fn(*args))
    return result, time.perf_counter() - start


def finite(state):
    return all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state))


def compile_fn(fn, *args):
    start = time.perf_counter()
    executable = fn.lower(*args).compile()
    return executable, time.perf_counter() - start


reset_exe, reset_compile = compile_fn(reset, keys)
initial, reset_time = timed(reset_exe, keys)
step_exe, step_compile = compile_fn(step, initial, action)
state, first_step = timed(step_exe, initial, action)
assert finite(initial) and finite(state)
times = []
for _ in range(5):
    state = initial
    start = time.perf_counter()
    for _ in range(8):
        state = step_exe(state, action)
    jax.block_until_ready(state)
    times.append(time.perf_counter() - start)
    assert finite(state)
assert np.any(np.asarray(state.pipeline_state.q) != np.asarray(initial.pipeline_state.q))
time.sleep(0.3)
stop.set()
thread.join()
assert samples and max(samples) <= total / 4
result = dict(gpu=smi("--id=0", "--query-gpu=name,driver_version"), devices=str(jax.devices()),
    backend=env.backend, dt=float(env.dt), obs_size=env.observation_size, action_size=env.action_size,
    batch=batch, action="zeros", reset_compile_s=reset_compile, step_compile_s=step_compile,
    reset_s=reset_time, first_step_s=first_step, synchronized_8_steps_s=times,
    median_control_transitions_per_s=batch*8/statistics.median(times),
    finite=True, progressed=True, gpu_total_MiB=total, sampled_process_peak_MiB=max(samples),
    memory_samples=len(samples), allocator_fraction=0.12, env_factory=str(inspect.signature(envs.get_environment)),
    ppo_train=str(inspect.signature(ppo.train)), evosax_algorithms=sorted(n for n in dir(algorithms) if not n.startswith("_")))
(root / "evidence/environment.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k:v for k,v in result.items() if k not in ("ppo_train","evosax_algorithms")}, indent=2))
