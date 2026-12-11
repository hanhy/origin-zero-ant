import shared as f
from local_plasticity import PlasticPolicy
from evosax.algorithms import Open_ES
import optax
from shared import jax, jp, np, serialization

plastic=f.args.model=="plastic"
assert f.args.model in ("a","plastic")
c=f.load(f.ROOT/("config/pilot_plastic.json" if plastic else "config/pilot_a_gain.json"))
late=f.load(f.ROOT/("config/pilot_plastic_continue.json" if plastic else "config/pilot_a_continue.json"))
obs,acts,hidden=f.env.observation_size,f.env.action_size,c["hidden"]
size=(obs+1)*hidden+(hidden+1)*acts
scale=jp.ones(obs).at[-f.env.sys.qd_size():].set(c["velocity_scale"])
rule=PlasticPolicy(obs,hidden,acts,scale,c) if plastic else None
n=c["population"]
limit=f.budget["es_live_steps"]


def fixed(w,x):
    a,b=jp.split(w,[(obs+1)*hidden])
    a,b=a.reshape(obs+1,hidden),b.reshape(hidden+1,acts)
    x=jp.clip(x*scale,-c["observation_clip"],c["observation_clip"])
    return c["output_gain"]*jp.tanh(jp.tanh(x@a[:-1]+a[-1])@b[:-1]+b[-1])


def policy(g,x,m):
    if plastic:
        return jax.vmap(rule.step)(g,m,x)
    return jax.vmap(fixed)(g,x),m


def memory(g):
    return rule.reset(g) if plastic else jp.zeros(())


def val_policy(g,x,m):
    return policy(jp.broadcast_to(g,(x.shape[0],g.shape[0])),x,m)


evaluate=f.make_validation(val_policy,lambda g,b:memory(jp.broadcast_to(g,(b,g.shape[0]))))


@jax.jit
def rollout(pop,ep,horizon,remaining):
    s=f.reset(jp.tile(ep,(n,1)))
    x0=s.pipeline_state.x.pos[:,0,0]
    def body(carry):
        t,s,m,x,length,alive,left=carry
        take=alive & (jp.cumsum(alive)<=left)
        cmd,next_m=policy(pop,s.obs,m)
        new=f.advance(s,cmd)
        return (t+1,new,next_m,jp.where(take,new.pipeline_state.x.pos[:,0,0],x),length+take,
                take & (new.done==0),left-take.sum())
    _,_,_,x,length,_,_=jax.lax.while_loop(lambda z:(z[0]<horizon)&(z[-1]>0)&jp.any(z[-2]),
        body,(0,s,memory(pop),x0,jp.zeros(n,jp.int32),jp.ones(n,bool),remaining))
    return x-x0,length


key,initkey=jax.random.split(jax.random.PRNGKey(f.args.seed))
mean=c["initial_weight_std"]*jax.random.normal(initkey,(size,))
if plastic:
    mean=jp.concatenate((mean,jp.asarray(c["plasticity"]["initial_coefficients"])))
algs=[Open_ES(n,mean,optimizer=optax.adam(cfg["learning_rate"]),std_schedule=optax.constant_schedule(cfg["search_std"])) for cfg in (c,late)]
state=algs[0].init(initkey,mean,algs[0].default_params)
steps=0
gen=0
latest=f.out/"latest.msgpack"
if latest.exists():
    ck=serialization.msgpack_restore(latest.read_bytes())
    state=jax.tree.map(jp.asarray,serialization.from_state_dict(state,ck["state"]))
    key,steps,gen=jp.asarray(ck["key"]),ck["steps"],ck["generation"]
    f.offset=ck["seconds"]


def checkpoint(path):
    f.save(path,serialization.to_bytes(dict(state=state,key=key,steps=steps,generation=gen,seconds=f.seconds())))


def validation():
    params=state.mean
    f.validate(evaluate,params,steps)
    f.save(f.out/"models"/f"{steps}.msgpack",serialization.to_bytes(params))


def at_validation():
    if steps==0 or steps==limit:
        return True
    row=f.load(f.out/"updates"/f"{gen}.json")
    return steps//100000>(steps-sum(row["lengths"]))//100000


if not (f.out/"complete.json").exists():
    if at_validation() and not (f.out/"models"/f"{steps}.msgpack").exists():
        validation()
        checkpoint(latest)
    while steps<limit:
        second=gen>=late["resume_after_generation"]
        cfg=late if second else c
        alg=algs[int(second)]
        if gen==late["resume_after_generation"]:
            state=state.replace(std=jp.asarray(cfg["search_std"]))
        key,ask,ep,tell=jax.random.split(key,4)
        pop,state=alg.ask(ask,state,alg.default_params)
        dx,length=rollout(pop,ep,cfg["train_horizon"],limit-steps)
        lengths=np.asarray(length).tolist()
        assert np.isfinite(np.asarray(dx)).all() and 0<sum(lengths)<=limit-steps
        state,_=alg.tell(tell,pop,-dx,state,alg.default_params)
        old=steps
        steps+=sum(lengths)
        gen+=1
        f.dump(f.out/"updates"/f"{gen}.json",dict(generation=gen,steps=steps,lengths=lengths,
               displacement=np.asarray(dx).tolist(),seconds=f.seconds()))
        checkpoint(latest)
        if steps//100000>old//100000 or steps==limit:
            validation()
            checkpoint(latest)
    f.complete(steps,dict(generations=gen,stop="exact live-step budget"))
