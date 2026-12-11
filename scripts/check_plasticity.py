"""Check the actual pilot policy against A on identical Ant observations."""
import pilot_a as pilot
import numpy as np
from flax import serialization

p = pilot.plastic
out = pilot.out
assert p is not None
final = (out/"last_validation.json").exists()
if final:
    info = pilot.json.loads((out/"last_validation.json").read_text())
    raw = serialization.msgpack_restore((out/f"checkpoint_{info['steps']}.msgpack").read_bytes())
    genome = pilot.jnp.asarray(raw["state"]["mean"])
else:
    _, initkey = pilot.jax.random.split(pilot.jax.random.PRNGKey(pilot.cfg["seed"]))
    initial = pilot.cfg["initial_weight_std"]*pilot.jax.random.normal(initkey,(pilot.size,))
    genome = pilot.jnp.concatenate((initial,pilot.jnp.asarray(pilot.cfg["plasticity"]["initial_coefficients"])))
    a = serialization.msgpack_restore((pilot.ROOT/"evidence/pilot_a_gain/checkpoint_0.msgpack").read_bytes())
    np.testing.assert_array_equal(initial,a["state"]["mean"])

state = pilot.env.reset(pilot.jax.random.PRNGKey(21000))
step = pilot.jax.jit(pilot.env.step)
initial = p.reset(genome)
w = initial
observations = []
errors = []
diff = []
for _ in range(64):
    x = state.obs
    observations.append(x)
    expected = pilot.action(initial,x)
    disabled, unchanged = p.step(genome,initial,x,enabled=False)
    errors.append(float(np.max(np.abs(expected-disabled))))
    np.testing.assert_array_equal(unchanged,initial)
    cmd,w = p.step(genome,w,x)
    diff.append(float(np.max(np.abs(w-initial))))
    state = step(state,cmd)
    if bool(state.done):
        break
assert max(errors)<=1e-6
assert 0<max(diff)<=p.rule["radius"]+1e-6
reset_w = p.reset(genome)
np.testing.assert_array_equal(reset_w,initial)
for x in observations:
    _,reset_w = p.step(genome,reset_w,x)
np.testing.assert_array_equal(reset_w,w)
report=dict(probe_steps=len(errors),disabled_vs_a_max_error=max(errors),reset_max_error=0,
    replay_final_weights_max_error=0,probe_max_drift=max(diff),
    evolved_raw_coefficients=np.asarray(genome[p.size:]).tolist(),
    local_rates=np.asarray(p.rule["rate_scale"]*pilot.jnp.tanh(genome[p.size:])).tolist())
if final:
    track=np.load(out/f"weights_{info['steps']}.npz")
    np.testing.assert_array_equal(track["initial_w"], initial)
    peaks=[]; updates=[]; clipping=[]
    for i,length in enumerate(track["lengths"]):
        peaks.append(float(track["max_abs_drift"][:length,i].max()))
        updates.append(float(track["max_abs_update"][:length,i].max()))
        clipping.extend(track["clip_fraction"][:length,i])
    assert min(updates)>0 and np.isfinite(peaks).all() and max(peaks)<=p.rule["radius"]+1e-6
    delta = track["final_w"]-track["initial_w"]
    first = delta[:,:p.split].reshape(-1,p.obs+1,p.hidden)
    second = delta[:,p.split:].reshape(-1,p.hidden+1,p.acts)
    assert np.all(first[:,-1,:]==0) and np.all(second[:,-1,:]==0)
    layer_peaks = [float(np.abs(layer[:,:-1,:]).max()) for layer in (first,second)]
    assert min(layer_peaks)>0
    report.update(final_layer_peak_drifts=layer_peaks,bias_drift=0,validation_episodes=len(peaks),episodes_with_updates=len(updates),
        maximum_live_drift=max(peaks),maximum_single_update=max(updates),
        mean_live_clip_fraction=float(np.mean(clipping)),training_steps=info["steps"])
pilot.dump(out/("plasticity_acceptance.json" if final else "plasticity_preflight.json"),report)
print(report)
