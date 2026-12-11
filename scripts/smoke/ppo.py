from common import OUT, env, jax, jnp, np, protocol, report, restored, serialization, trajectory, write
from brax.training.agents.ppo import train

if (OUT / "ppo.msgpack").exists():
    raise SystemExit("PPO update already recorded.")
# Brax 0.14.2 calls a removed JAX helper. Single GPU pmap expects a leading device axis.
if not hasattr(jax, "device_put_replicated"):
    def replicate_one(tree, devices):
        assert len(devices) == 1
        return jax.tree.map(lambda x: jax.device_put(jnp.expand_dims(x, 0), devices[0]), tree)
    jax.device_put_replicated = replicate_one

snapshots = []
def callback(step_count, make_policy, params):
    snapshots.append((int(step_count), jax.device_get(params)))
    if step_count > 0:
        write("ppo.msgpack", serialization.to_bytes(params))

make, params, metrics = train.train(environment=env, num_timesteps=2, num_envs=1,
    episode_length=8, unroll_length=2, batch_size=1, num_minibatches=1,
    num_updates_per_batch=1, num_evals=1, num_eval_envs=1, run_evals=False,
    seed=protocol["pilot_seeds"][1], policy_params_fn=callback)
assert [s for s,_ in snapshots] == [0, 2]
delta = max(float(np.max(np.abs(a-b))) for a,b in zip(
    jax.tree.leaves(snapshots[0][1][1]), jax.tree.leaves(snapshots[1][1][1]), strict=True))
assert delta > 0
def evaluate(p):
    policy = jax.jit(make(p, deterministic=True))
    return trajectory(lambda obs: policy(obs, jax.random.PRNGKey(0))[0], protocol["validation_seeds"][0])
before = evaluate(params)
assert before == evaluate(restored("ppo.msgpack", params))
report("ppo.json", dict(training_steps=2, optimizer_updates=1, policy_max_abs_change=delta,
    exact_loaded_eval=True, trajectory=before, metrics={k:float(v) for k,v in metrics.items()}))
