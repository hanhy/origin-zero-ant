"""Recompute the acceptance statistics from saved rollout positions and rewards."""
import json
import sys
from pathlib import Path

from flax import serialization
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/"evidence"/(sys.argv[1] if len(sys.argv)>1 else "pilot_a")
protocol=json.loads((root/"config/protocol.json").read_text())
last=json.loads((out/"last_validation.json").read_text())
steps=last["steps"]
checkpoint=serialization.msgpack_restore((out/f"checkpoint_{steps}.msgpack").read_bytes())
history=json.loads((out/"training.json").read_text())
assert steps==checkpoint["steps"]==sum(sum(g["lengths"]) for g in history)
results=[]
for path in sorted(out.glob("validation_*.json"),key=lambda p:int(p.stem.split("_")[1])):
    summary=json.loads(path.read_text())
    run=np.load(path.with_suffix(".npz"))
    assert run["seeds"].tolist()==protocol["validation_seeds"]
    n=len(run["seeds"])
    lengths=run["lengths"]
    dx=run["x"][lengths,np.arange(n)].astype(float)-run["x"][0].astype(float)
    speeds=dx/(protocol["environment"]["episode_control_steps"]*float(run["dt"]))
    rewards=run["reward"].sum(axis=0,dtype=float)
    np.testing.assert_allclose(speeds,[r["speed"] for r in summary["episodes"]],rtol=0,atol=1e-8)
    np.testing.assert_allclose(rewards,[r["reward"] for r in summary["episodes"]],rtol=0,atol=1e-8)
    results.append(dict(steps=summary["training_steps"],mean_m_s=float(speeds.mean()),
        sd_m_s=float(speeds.std(ddof=1)),mean_reward=float(rewards.mean()),
        sd_reward=float(rewards.std(ddof=1)),n=n,full_length=int(sum(lengths==1000)),
        threshold_episodes=int(sum(speeds>=0.5))))
crossing=next((r["steps"] for r in results if r["mean_m_s"]>=0.5),None)
replay=json.loads((out/"replay.json").read_text())
assert replay["seed"]==last["median_seed"]
data=dict(validation=results,first_crossing_steps=crossing,last=last,replay=replay)
(out/"audit.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
print(results[-1],crossing)
