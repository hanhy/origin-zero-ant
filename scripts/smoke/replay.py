"""Independent deterministic replay audit; never runs a training generation."""
import os
import sys
from pathlib import Path
platform = sys.argv[2] if len(sys.argv) > 2 else "cpu"
assert platform in ("cpu", "cuda")
os.environ["SMOKE_JAX_PLATFORM"] = platform
if platform == "cuda":
    os.environ["XLA_FLAGS"] = "--xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0"
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path.cwd() / ".cache/replay-jax")
    os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
from common import OUT, env, jax, jnp, json, np, protocol, report, restored, trajectory
import optax
from evosax.algorithms import Open_ES

assert jax.default_backend() == ("gpu" if platform == "cuda" else "cpu")
shape = (env.observation_size, env.action_size)
algo = Open_ES(4, jnp.zeros(shape), optimizer=optax.adam(0.01))
initial = algo.init(jax.random.PRNGKey(0), jnp.zeros(shape), algo.default_params)
template = dict(state=initial, key=jax.random.PRNGKey(101), steps=0)
for i in (1, 2):
    ckpt = restored(f"gen{i}.msgpack", template)
    weights = algo.get_mean(ckpt["state"])
    rows = trajectory(lambda obs: jnp.tanh(obs @ weights), protocol["validation_seeds"][0])
    name = f"gen{i}_{platform}_eval.json"
    if sys.argv[1] == "record":
        report(name, rows)
    elif sys.argv[1] == "verify":
        expected = json.loads((OUT / name).read_text())
        assert len(rows) == len(expected)
        for a,b in zip(rows,expected):
            for field in a:
                np.testing.assert_allclose(a[field], b[field], rtol=0, atol=1e-5)
    else:
        raise SystemExit("use record or verify")
if sys.argv[1] == "verify":
    report(f"{platform}_replay.json", dict(generations=[1,2], seed=protocol["validation_seeds"][0],
        cross_process=True, atol=1e-5, pass_check=True, backend=platform+"/mjx"))
