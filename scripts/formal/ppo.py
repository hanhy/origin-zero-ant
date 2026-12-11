"""Run installed Brax PPO updates to the paired plastic model's elapsed budget."""
import time
import shared as f
import brax_ppo
from shared import jax, jp, np, serialization

assert f.args.model=="ppo"
if not hasattr(jax,"device_put_replicated"):
    def replicate(tree,devices):
        assert len(devices)==1
        return jax.tree.map(lambda x:jax.device_put(jp.expand_dims(x,0),devices[0]),tree)
    jax.device_put_replicated=replicate


class Runtime:
    def __init__(self):
        self.target=f.load(f.out.parent/"plastic"/"complete.json")["active_seconds"]
        self.latest=f.out/"latest.msgpack"
        self.last_validation=-1
        self.eval_cost=1.
        self.update_cost=0.1
        self.last_time=None
        self.simulate=None
        self.steps=0

    def restore(self,template):
        if not self.latest.exists():
            return template
        ck=serialization.msgpack_restore(self.latest.read_bytes())
        f.offset=ck["seconds"]
        self.last_validation=ck["steps"]
        self.eval_cost=ck["eval_cost"]
        self.update_cost=ck["update_cost"]
        leaves, structure = jax.tree.flatten(template)
        saved = ck["leaves"]
        assert len(leaves)==len(saved)
        restored=[]
        for index, example in enumerate(leaves):
            value=jp.asarray(saved[str(index)])
            assert value.shape==example.shape and value.dtype==example.dtype
            restored.append(value)
        return jax.tree.unflatten(structure,restored)

    def boundary(self,steps,make_policy,params,metrics,state):
        now=time.monotonic()
        if self.last_time is not None:
            duration=now-self.last_time
            self.update_cost=duration if not self.steps else 0.8*self.update_cost+0.2*duration
            f.dump(f.out/"updates"/f"{steps}.json",dict(steps=steps,seconds=f.seconds(),
                metrics={k:float(v) for k,v in metrics.items()}))
        self.steps=steps
        if self.simulate is None:
            def policy(p,x,memory):
                return make_policy(p,deterministic=True)(x,jax.random.PRNGKey(0))[0],memory
            self.simulate=f.make_validation(policy,lambda p,b:jp.zeros(()))
        final=steps>0 and f.seconds()+self.eval_cost+self.update_cost>=self.target
        scheduled=self.last_validation<0 or steps//100000>self.last_validation//100000
        if final or scheduled:
            start=time.monotonic()
            f.validate(self.simulate,params,steps)
            f.save(f.out/"models"/f"{steps}.msgpack",serialization.to_bytes(params))
            self.last_validation=steps
            ck=dict(steps=steps,seconds=f.seconds(),leaves=jax.tree.leaves(state),eval_cost=self.eval_cost,update_cost=self.update_cost)
            f.save(self.latest,serialization.to_bytes(ck))
            duration=time.monotonic()-start
            if steps:
                self.eval_cost=duration
            # A just-completed scheduled checkpoint can also be the final one.
            if steps and f.seconds()+self.update_cost>=self.target:
                final=True
        self.last_time=time.monotonic()
        return final


if not (f.out/"complete.json").exists():
    runtime=Runtime()
    batch=f.budget["ppo"]
    interaction_step=batch["unroll_length"]*batch["batch_size"]*batch["num_minibatches"]
    # One complete batch and all of its optimizer passes per callback.
    max_updates=100000
    brax_ppo.train(environment=f.env,seed=f.args.seed,num_timesteps=interaction_step*max_updates,
        num_evals=max_updates+1,num_eval_envs=1,run_evals=False,max_devices_per_host=1,runtime=runtime,**batch)
    f.complete(runtime.steps,dict(ppo_updates=runtime.steps//interaction_step,
        target_seconds=runtime.target,stop="paired plastic wall budget at completed PPO update"))
