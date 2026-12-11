"""Two logical generations. Replay consumes only saved fitness, never new rollouts."""
import sys
from common import OUT, env, jax, jnp, json, np, protocol, report, reset, restored, serialization, step, trajectory, write
import optax
from evosax.algorithms import Open_ES

n = 4
shape = (env.observation_size, env.action_size)
algo = Open_ES(n, jnp.zeros(shape), optimizer=optax.adam(0.01))
params = algo.default_params
initial = algo.init(jax.random.PRNGKey(0), jnp.zeros(shape), params)
seed = protocol["pilot_seeds"][0]
template = dict(state=initial, key=jax.random.PRNGKey(seed), steps=0)


def candidates(checkpoint):
    key, ask, episode, tell = jax.random.split(checkpoint["key"], 4)
    population, state = algo.ask(ask, checkpoint["state"], params)
    return key, episode, tell, population, state


def finish(previous, keys, dx, lengths):
    key, _, tell, population, state = keys
    state, _ = algo.tell(tell, population, -jnp.asarray(dx), state, params)
    return dict(state=state, key=key, steps=int(previous["steps"]) + sum(lengths))


def generation(previous, i):
    keys = candidates(previous)
    _, episode, _, population, _ = keys
    state0 = reset(episode)
    dx, lengths, traces = [], [], []
    for weights in population:
        state = state0
        track = []
        for t in range(8):
            state = step(state, jnp.tanh(state.obs @ weights))
            track.append([t, float(state.pipeline_state.x.pos[0, 0]), float(state.reward), bool(state.done)])
            if track[-1][-1]:
                break
        dx.append(track[-1][1] - float(state0.pipeline_state.x.pos[0, 0]))
        lengths.append(len(track))
        traces.append(track)
    result = finish(previous, keys, dx, lengths)
    assert int(result["state"].generation_counter) == i
    report(f"gen{i}.json", dict(generation=i, dx=dx, lengths=lengths, steps=result["steps"], traces=traces))
    write(f"gen{i}.msgpack", serialization.to_bytes(result))
    return result


def evaluation(checkpoint):
    w = algo.get_mean(checkpoint["state"])
    return trajectory(lambda obs: jnp.tanh(obs @ w), protocol["validation_seeds"][0])


def same(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(x, y)


if sys.argv[1] == "run":
    if (OUT / "gen1.msgpack").exists():
        raise SystemExit("A checkpoint already exists; use resume or verify.")
    first = generation(template, 1)
    report("gen1_eval.json", evaluation(first))
    # Continuous reference at the boundary: full state, next keys and candidates.
    import hashlib
    def fingerprint(x):
        return hashlib.sha256(serialization.to_bytes(x)).hexdigest()
    report("boundary.json", dict(next_candidates=fingerprint(candidates(first)[3])))
elif sys.argv[1] == "resume":
    import hashlib
    first = restored("gen1.msgpack", template)
    expected = json.loads((OUT / "boundary.json").read_text())
    assert hashlib.sha256(serialization.to_bytes(candidates(first)[3])).hexdigest() == expected["next_candidates"]
    # Cross-process trajectory checks are in replay.py.
    if not (OUT / "gen2.msgpack").exists():
        final = generation(first, 2)
    else:
        final = restored("gen2.msgpack", template)
    if not (OUT / "gen2_eval.json").exists():
        report("gen2_eval.json", evaluation(final))
elif sys.argv[1] == "verify":
    # Reconstruct an uninterrupted optimizer path with already recorded outcomes.
    ref = template
    for i in (1, 2):
        log = json.loads((OUT / f"gen{i}.json").read_text())
        ref = finish(ref, candidates(ref), log["dx"], log["lengths"])
        same(ref, restored(f"gen{i}.msgpack", template))
    # GPU cross-process drift stays visible in the evidence.
    report("resume_verification.json", dict(training_generations=2, steps=int(ref["steps"]),
           replay_training_interactions=0, exact_optimizer_rng_model_and_steps=True,
           gpu_replay="see gen1_reload_errors.json; CPU audit separate", generations_logged=[1,2]))
else:
    raise SystemExit("use run, resume or verify")
