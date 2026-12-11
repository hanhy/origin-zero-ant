"""Audit completed normal-training runs from raw update and validation logs."""
import csv
import hashlib
import numpy as np
from flax import serialization
import json
from pathlib import Path
import statistics

root=Path(__file__).resolve().parents[2]
budget=json.loads((root/"config/formal_budget.json").read_text())
protocol=json.loads((root/"config/protocol.json").read_text())
base=root/"evidence/formal"
dt=json.loads((root/"evidence/environment.json").read_text())["dt"]
rows=[]
initial_digests={model:set() for model in budget["order_per_seed"]}
def read(path):
    return json.loads(path.read_text())
for seed in budget["training_seeds"]:
    paired={}
    for model in budget["order_per_seed"]:
        p=base/str(seed)/model
        if not (p/"complete.json").exists():
            continue
        result=read(p/"complete.json")
        initial_bytes=(p/"models"/"0.msgpack").read_bytes()
        initial_hash=hashlib.sha256(initial_bytes).hexdigest()
        assert initial_hash not in initial_digests[model]
        initial_digests[model].add(initial_hash)
        if model=="a":
            fixed_initial=serialization.msgpack_restore(initial_bytes)
            plastic_initial=serialization.msgpack_restore((p.parent/"plastic"/"models"/"0.msgpack").read_bytes())
            assert len(plastic_initial)==len(fixed_initial)+2
            np.testing.assert_array_equal(fixed_initial,plastic_initial[:-2])
        final=result["training_steps"]
        transitions=0
        expected=[0]
        updates=sorted((int(f.stem),f) for f in (p/"updates").glob("*.json"))
        for index,(key,path) in enumerate(updates,1):
            data=read(path)
            before=transitions
            if model=="ppo":
                c=budget["ppo"]
                transitions+=c["unroll_length"]*c["batch_size"]*c["num_minibatches"]
                assert key==transitions
            else:
                assert key==index and data["generation"]==index and len(data["lengths"])==128
                assert min(data["lengths"])>=0
                transitions+=sum(data["lengths"])
            assert data["steps"]==transitions
            if transitions//100000>before//100000 or transitions==final:
                expected.append(transitions)
        assert transitions==final
        assert expected==sorted(int(f.stem) for f in (p/"validation").glob("*.json"))
        assert expected==sorted(int(f.stem) for f in (p/"models").glob("*.msgpack"))
        latest=serialization.msgpack_restore((p/"latest.msgpack").read_bytes())
        assert latest["steps"]==final
        saved=(p/"models"/f"{final}.msgpack").read_bytes()
        result["final_model_sha256"]=hashlib.sha256(saved).hexdigest()
        if model!="ppo":
            np.testing.assert_array_equal(latest["state"]["mean"],serialization.msgpack_restore(saved))
            assert "opt_state" in latest["state"] and "key" in latest
        else:
            assert latest["leaves"]
            def arrays(tree):
                if isinstance(tree,dict):
                    for child in tree.values():
                        yield from arrays(child)
                else:
                    yield np.asarray(tree)
            def digest(a):
                return (a.shape,str(a.dtype),hashlib.sha256(a.tobytes()).digest())
            available={digest(a[0]) for a in arrays(latest["leaves"]) if a.ndim and a.shape[0]==1}
            assert all(digest(a) in available for a in arrays(serialization.msgpack_restore(saved)))
        first=None
        all_validation_steps=0
        for steps in expected:
            v=read(p/"validation"/f"{steps}.json")
            eps=v["episodes"]
            assert [r["seed"] for r in eps]==protocol["validation_seeds"]
            speeds=[(r["x_end"]-r["x0"])/(protocol["environment"]["episode_control_steps"]*dt) for r in eps]
            assert max(abs(s-r["speed"]) for s,r in zip(speeds,eps))<1e-8
            assert abs(statistics.mean(speeds)-v["mean"])<1e-8
            if v["mean"]>=0.5 and first is None:
                first=steps
            all_validation_steps+=sum(r["length"] for r in eps)
        assert result["threshold_steps"]==first and result["validation_steps"]==all_validation_steps
        paired[model]=result
        if model=="ppo":
            target=paired["plastic"]["active_seconds"]
            assert result["target_seconds"]==target
            result["deviation_seconds"]=result["active_seconds"]-target
            assert abs(result["deviation_seconds"])<=max(5,0.01*target)
        else:
            assert final==budget["es_live_steps"]
        samples={}
        with (p/"gpu.csv").open() as stream:
            for timestamp,pid,mib in csv.reader(stream):
                if int(mib)>0:
                    samples.setdefault(pid,[]).append((float(timestamp),int(mib)))
        result["sampled_gpu_hours"]=sum(s[-1][0]-s[0][0] for s in samples.values())/3600
        result["sampled_peak_MiB"]=max(m for s in samples.values() for _,m in s)
        assert result["sampled_peak_MiB"]<=24455*0.25
        rows.append(result)
summary=dict(runs=rows,complete_count=len(rows),budget_steps=budget["es_live_steps"],
    gpu_hours_method="sum(last positive - first positive memory sample) per process; approx at 2s cadence")
(base/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
print("audited",len(rows),"/ 9")
