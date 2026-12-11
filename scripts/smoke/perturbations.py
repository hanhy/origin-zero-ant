"""Use the frozen onset on a pilot state, without evaluating trained policies."""
import copy
from common import env, jax, jnp, np, protocol, report, reset, step

conditions = protocol["test_conditions"]
onset = protocol["test_cases"][0]["onset"]
model = env.sys.mj_model
floor = model.geom("floor").id
alternate = copy.copy(env)
alternate.sys = env.sys.replace(geom_friction=env.sys.geom_friction.at[floor, 0].multiply(
    conditions["floor_sliding_friction_scale"]))
low_step = jax.jit(alternate.step)
legs = {"front_left_off": 1, "front_right_off": 2, "back_left_off": 3, "back_right_off": 4}
for name, number in legs.items():
    ids = [model.actuator_trnid[i, 0] for i in conditions[name]]
    assert [model.joint(int(i)).name for i in ids] == [f"hip_{number}", f"ankle_{number}"]


def dispatch(name, t, action):
    if t < onset:
        return step, action
    if name in legs:
        return step, action.at[jnp.array(conditions[name])].set(0)
    if name == "action_scale":
        return step, action * conditions[name]
    return (low_step if name == "floor_sliding_friction_scale" else step), action


def contact(state):
    c = state.pipeline_state._impl.contact
    active = (np.asarray(c.dist) <= 0) & ((np.asarray(c.geom1)==floor) | (np.asarray(c.geom2)==floor))
    return np.asarray(c.friction)[active, 0].tolist()


state = reset(jax.random.PRNGKey(protocol["pilot_seeds"][2]))
for t in range(onset):
    action = jnp.full(env.action_size, 0.05)
    for name in conditions:
        fn, cmd = dispatch(name, t, action)
        assert fn is step and cmd is action
    state = step(state, action)
    assert not bool(state.done), f"pilot terminated at {t}"

action = jnp.linspace(0.15, 0.5, env.action_size)
states = dict.fromkeys(conditions, state)
rows = []
for t in range(onset, onset + 5):
    for name in conditions:
        fn, cmd = dispatch(name, t, action)
        branch = fn(states[name], cmd)
        expected = np.array(action)
        if name in legs:
            expected[conditions[name]] = 0
        elif name == "action_scale":
            expected *= conditions[name]
        np.testing.assert_allclose(branch.pipeline_state.ctrl, expected, atol=0, rtol=0)
        assert not bool(branch.done)
        states[name] = branch
    base = states["normal"]
    for name, branch in states.items():
        dq = float(jnp.max(jnp.abs(branch.pipeline_state.qd - base.pipeline_state.qd)))
        if name in legs or name == "action_scale":
            assert dq > 1e-7
        rows.append(dict(t=t, condition=name, ctrl=np.asarray(branch.pipeline_state.ctrl).tolist(),
                         max_abs_qvel_delta=dq, active_floor_friction=contact(branch)))
fr = [r for r in rows if r["condition"] == "floor_sliding_friction_scale"]
normal = [r for r in rows if r["condition"] == "normal"]
assert any(r["active_floor_friction"] for r in normal)
effective = any(r["max_abs_qvel_delta"] > 1e-7 and r["active_floor_friction"] and
                r["active_floor_friction"] != b["active_floor_friction"] for r,b in zip(fr,normal))
report("perturbations.json", dict(pilot_seed=protocol["pilot_seeds"][2], onset=onset,
    checked_pre_steps=onset, same_state_at_switch=True, normal_control=True, leg_map=legs,
    floor_parameter=[float(sys.geom_friction[floor,0]) for sys in (env.sys,alternate.sys)],
    friction_mix=str(env.sys.opt.fricmix), friction_effective=effective,
    status="pass" if effective else "floor parameter changes but effective contact perturbation unavailable",
    rows=rows))
