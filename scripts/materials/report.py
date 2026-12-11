"""Build stage-seven figures, tables and REPORT.md from recorded results."""
import csv
import json
import os
from pathlib import Path

root=Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR",str(root/".cache/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

load=lambda p:json.loads(p.read_text())
out=root/"results";out.mkdir(exist_ok=True)
raw=root/"evidence/paired"
form=root/"evidence/formal"
protocol=load(root/"config/protocol.json")
manifest=load(raw/"manifest.json")
g=load(raw/"summary.json")["groups"]
runs=load(form/"audit.json")["runs"]
selection=load(out/"video_selection.json")
seeds=protocol["training_seeds"]
models=["plastic","a","ppo"]
names={"plastic":"Plastic","a":"Fixed A","ppo":"PPO"}
cn={"plastic":"可塑性","a":"基线 A","ppo":"PPO"}
colors={"plastic":"#007f77","a":"#ce592b","ppo":"#51478d"}
conditions=manifest["conditions"]
en=["Normal reference","Front left off","Front right off","Back left off","Back right off","Actions × 0.5"]
zh=["正常对照","左前腿失效","右前腿失效","左后腿失效","右后腿失效","动作减半"]
legs=[k for k in conditions if k.endswith("_off")]
relative=np.arange(-100,200);curves={};full={};ret={};rewards={}
for m in models:
    for cond in conditions:
        curves[m,cond]=[];ret[m,cond]=[];full[m,cond]=[];rewards[m,cond]=[]
        for seed in seeds:
            with np.load(raw/str(seed)/m/(cond+".npz")) as z:
                x=z["x"].astype(float);dt=float(z["dt"]);o=z["onsets"]
                v=np.diff(x,axis=0)/dt
                aligned=v[o[:,None]+relative,np.arange(len(o))[:,None]].mean(axis=0)
                curves[m,cond].append(aligned)
                pre=aligned[:100].mean()
                ret[m,cond].append(aligned[100:].mean()/pre if pre>=0.1 else np.nan)
                full[m,cond].append(v.mean())
                rewards[m,cond].append(z["reward"].sum(axis=0,dtype=float).mean())
        np.testing.assert_allclose(ret[m,cond],np.asarray(g[cond]["models"][m]["retention"]["values"], dtype=float),atol=1e-10)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
def style(ax):
    ax.set_axisbelow(True);ax.grid(axis="y",alpha=.22)
def band(ax,x,Y,m):
    mean=np.mean(Y,axis=0);sd=np.std(Y,axis=0,ddof=1)
    ax.fill_between(x,mean-sd,mean+sd,color=colors[m],alpha=.15,lw=0)
    ax.plot(x,mean,color=colors[m],lw=1.35,label=names[m])
def recovery(group,filename):
    fig,axes=plt.subplots(2,3,figsize=(13,6.8),sharex=True,sharey=True)
    fig.subplots_adjust(top=.81,bottom=.12,left=.075,right=.98,hspace=.32,wspace=.15)
    fig.suptitle("Forward speed around disturbance onset  |  "+" and ".join(names[m] for m in group),x=.075,ha="left",y=.98,fontsize=19)
    fig.text(.075,.885,"Lines: seed means   •   Bands: ±1 sample SD across 3 training seeds, 20 paired episodes per seed\nStep 0: switch (reference time for normal). Velocity after termination is zero.",fontsize=10)
    for ax,c,title in zip(axes.flat,conditions,en):
        for m in group: band(ax,relative,curves[m,c],m)
        ax.axvline(0,ls="--",lw=1,c="#323a41");ax.set_title(title,loc="left");style(ax)
    axes.flat[0].legend(frameon=False,loc="upper left",fontsize=8)
    fig.supxlabel("Control steps relative to onset");fig.supylabel("Forward speed (m/s)")
    fig.savefig(out/filename,dpi=145);plt.close(fig)
recovery(models[:2],"recovery_es.png")
recovery(models[2:],"recovery_ppo.png")

fig,ax=plt.subplots(figsize=(12.8,4.3));fig.subplots_adjust(top=.72,bottom=.20,left=.09,right=.96)
matrix=np.array([[100*np.mean(ret[m,c]) for c in conditions]+[np.nan] for m in models])
cm=plt.get_cmap("YlGnBu").copy();cm.set_bad("#e7e9ec")
ax.imshow(matrix,cmap=cm,norm=Normalize(0,100),aspect="auto")
for i,m in enumerate(models):
    for j in range(len(conditions)+1):
        val=matrix[i,j];txt="N/A" if np.isnan(val) else f"{val:.1f}%\n± {100*np.std(ret[m,conditions[j]],ddof=1):.1f}"
        ax.text(j,i,txt,ha="center",va="center",color="white" if val>58 else "#15232f",fontsize=11)
ax.set_xticks(range(7),["Normal","Front left","Front right","Back left","Back right","Actions × 0.5","Floor friction"])
ax.set_yticks(range(3),[names[m] for m in models]);ax.axvline(.5,color="white",lw=4)
ax.tick_params(length=0);ax.spines[:].set_visible(False)
fig.suptitle("Forward-speed retention by condition",x=.09,y=.97,ha="left",fontsize=19)
fig.text(.09,.805,"Normal = training reference. All other columns are test-only; four limb columns disable both motors of the named leg.")
missing_note="N/A: low pre-speed or unavailable friction." if np.isnan(matrix[:,:-1]).any() else "N/A: no effective friction change."
fig.text(.09,.065,"Post 200-step speed / pre 100-step speed. Mean ± SD across 3 training seeds; 20 paired cases per seed. "+missing_note)
fig.savefig(out/"retention.png",dpi=145);plt.close(fig)

training={}
for r in runs:
    k=(r["model"],r["seed"]);folder=form/str(k[1])/k[0]/"validation"
    v=[load(p) for p in sorted(folder.glob("*.json"),key=lambda p:int(p.stem))]
    xs=[a["steps"] for a in v];ys=[np.mean([b["speed"] for b in a["episodes"]]) for a in v]
    np.testing.assert_allclose(ys,[a["mean"] for a in v]);training[k]=(xs,ys)
fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharex=True);fig.subplots_adjust(top=.74,bottom=.18,left=.08,right=.98,wspace=.18)
for ax,group in zip(axes,(models[:2],models[2:])):
    for m in group:
        end=min(training[m,s][0][-1] for s in seeds)
        grid=np.unique(np.r_[np.arange(0,end,100000),end])
        band(ax,grid/1e6,[np.interp(grid,*training[m,s]) for s in seeds],m)
        for s in seeds:
            x,y=training[m,s];ax.scatter(x[-1]/1e6,y[-1],s=13,c=colors[m],zorder=4)
    ax.axhline(.5,c="#555",lw=.9,ls="--");style(ax);ax.legend(frameon=False);ax.set_title("Evolution" if len(group)==2 else "PPO",loc="left")
fig.suptitle("Normal validation speed during training",x=.08,y=.98,ha="left",fontsize=19)
fig.text(.08,.85,"Mean ±1 sample SD across 3 seeds; 20 normal episodes per checkpoint. Dashed line: 0.5 m/s. Dots: individual endpoints.")
fig.supxlabel("Actual training environment steps (millions); seed curves interpolated over common support")
fig.supylabel("Forward speed (m/s)")
fig.savefig(out/"training.png",dpi=145);plt.close(fig)

def avg_sd(x,d=3):
    if not np.isfinite(np.asarray(x,dtype=float)).all():
        return "缺失（前窗速度不足）"
    return f"{np.mean(x):.{d}f} ± {np.std(x,ddof=1):.{d}f}"
def mdtable(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"---|"*len(header)]+["| "+" | ".join(map(str,r))+" |" for r in rows])
fields=["模型","正常测试速度 (m/s)","正常测试回合奖励","两类等权保持率 (%)","训练步数 (百万)","训练墙钟 (秒)","预算内达标"]
table=[]
for m in models:
    rows=[r for r in runs if r["model"]==m]
    ratios=g["available_two_classes"]["models"][m]["retention"]["values"]
    table.append([cn[m],avg_sd(full[m,"normal"]),avg_sd(rewards[m,"normal"],1),avg_sd(np.array(ratios,dtype=float)*100,2),
                  avg_sd([r["training_steps"]/1e6 for r in rows]),avg_sd([r["active_seconds"] for r in rows],2),
                  f'{sum(r["threshold_steps"] is not None for r in rows)}/{len(rows)}'])
with (out/"summary.csv").open("w",newline="") as fh:
    w=csv.writer(fh);w.writerow(fields);w.writerows(table)
def pctstat(k):
    return avg_sd(np.array(g[k]["plastic_minus_a"]["retention"]["values"],dtype=float)*100,2)
classes=["legs_equal","action_scale","available_two_classes"]
comp=[]
for cond,label in [*zip(conditions,zh),("legs_equal","四腿等权"),("available_two_classes","两个可用类别等权")]:
    a=g[cond]
    delta=np.array(a["plastic_minus_a"]["retention"]["values"],dtype=float)*100
    comp.append([label,*[avg_sd(100*np.array(a["models"][m]["retention"]["values"],dtype=float),2) for m in models],
                 avg_sd(delta,2),str(sum(delta>0))+"/"+str(sum(np.isfinite(delta)))])
cost_rows=[]
for r in runs:
    first=r["threshold_steps"]
    cost_rows.append([r["seed"],cn[r["model"]],f'{r["training_steps"]:,}',f'{r["active_seconds"]:.2f}',
        f'{first:,}' if first is not None else "预算内未达到",f'{r["threshold_seconds"]:.2f}' if first is not None else "—"])
proto_seeds=", ".join(map(str,seeds)); ncase=len(manifest["cases"]); dt=manifest["dt"]
summary=load(raw/"summary.json")
net=load(root/"config/pilot_plastic.json");budget=load(root/"config/formal_budget.json");late=load(root/"config/pilot_a_continue.json")
rates=net["plasticity"];smoke=load(root/"evidence/smoke/perturbations.json")
deps=root/"evidence/requirements.txt"
versions={line.split("==")[0].lower():line.split("==")[1] for line in deps.read_text().splitlines() if "==" in line}
hardware=load(root/"evidence/environment.json")
win=[zh[i] for i,k in enumerate(conditions) if k!="normal" and (g[k]["plastic_minus_a"]["retention"]["mean"] or 0)>0]
loss=[zh[i] for i,k in enumerate(conditions) if k!="normal" and (g[k]["plastic_minus_a"]["retention"]["mean"] or 0)<0]
picked=next(row for row in selection["sorted_cases"] if row["test_seed"]==selection["test_seed"])
abs_speed=lambda c,m,k:g[c]["models"][m][k]["mean"]
legs_tail=[abs_speed("legs_equal",m,k) for m in models[:2] for k in ("post_0_49","post_150_199")]
wall=sum(r["active_seconds"] for r in runs);gpu=sum(r["sampled_gpu_hours"] for r in runs)
recovery_rows=[]
for k,label in zip(classes[:2],["四腿等权","动作减半"]):
    for m in models:
        cell=g[k]["models"][m]
        recovery_rows.append([label,cn[m],*[avg_sd(cell[key]["values"]) for key in ("pre","post_0_49","post_50_99","post_100_149","post_150_199","post")],
                              avg_sd(100*np.array(cell["term_rate"]["values"]),1)])
ppo_delta=[r["deviation_seconds"] for r in runs if r["model"]=="ppo"]
parts=[
"# Origin Zero 首轮 Ant 仿真验证",
f"四条腿分别失效并等权平均，可塑性相对 A 的配对保持率差为 {pctstat('legs_equal')} 个百分点；动作减半时为 {pctstat('action_scale')} 个百分点。两类等权差为 {pctstat('available_two_classes')} 个百分点。地面摩擦未形成有效扰动，预注册的三类总体结果缺失。",
"## 实验设置",
f"三种模型只在正常 Brax Ant（MJX）中训练。正式训练种子为 {proto_seeds}；每个最终模型在每个条件下使用相同的 {ncase} 个测试种子和切换时刻。共 {summary['verified_checkpoints']} 个锁定检查点、{summary['episodes']:,} 个回合。扰动不向策略提供提示。前进速度取躯干世界 x 位移除以计划仿真时间。回合有 {protocol['environment']['episode_control_steps']:,} 个控制步，每步约 {dt:.2f} 秒。提前终止后不重置，剩余位移和奖励均记零。",
f"可塑性和 A 均采用前馈 tanh 网络，隐藏层 {net['hidden']} 个单元、动作增益 {net['output_gain']}。使用种群 {net['population']} 的 Open_ES，以正常环境向前位移为适应度，两个模型都进化初始权重。可塑性另进化每层一个系数 c，每步动作计算后按 Δw = {rates['rate_scale']}·tanh(c)·pre·post 更新，限制在初始权重 ±{rates['radius']} 内；偏置固定，每回合复位。全程无反向传播。A 在回合内权重固定。两者使用 A 先导阶段选定的同一配置和第 {late['resume_after_generation']} 代后的续训设置。PPO 使用 Brax 梯度优化，测试时使用确定性动作。",
f"每个进化模型每种子恰好训练 {budget['es_live_steps']:,} 个有效交互步。PPO 按同种子可塑性模型的训练墙钟预算在完整更新边界停止，三次实际偏差范围为 {min(ppo_delta):+.2f} 至 {max(ppo_delta):+.2f} 秒。三种模型均用预算末检查点。原始 GPU 环境为 {hardware['gpu']}。核心依赖为 "+", ".join(f"{k} {versions[k]}" for k in ("jax","brax","evosax","mujoco"))+"。[依赖锁定](evidence/requirements.txt) · [训练预算](config/formal_budget.json) · [检查点哈希和测试清单](evidence/paired/manifest.json)",
"## 正常表现、保持率与成本",
"正常表现来自第六项**正常测试对照**。先在每个训练种子内平均配对回合，再报告三个独立训练种子的均值 ± 样本标准差。达标按训练期间独立的正常验证集判断。",
mdtable(fields,table),
f"九次正式运行合计训练墙钟 {wall/3600:.3f} 小时，采样估算 {gpu:.3f} GPU·小时。达标成本为首次正常验证均速达到 0.5 m/s 时的实际步数和墙钟。未达标运行保留在模型总体结果中。[汇总表 CSV](results/summary.csv)",
mdtable(["种子","模型","最终训练步","实际墙钟 s","首次达标步","首次达标墙钟 s"],cost_rows),
"![按真实环境步数绘制的训练曲线](results/training.png)",
"训练曲线按实际训练环境步对齐，在各模型三个种子的共同观测区间内线性插值后计算均值与标准差。点表示各次最终验证结果；虚线表示冻结的达标阈值。",
"## 扰动保持率",
"对每个训练种子、每个条件，先分别平均 20 个测试回合在切换前 100 步及后 200 步的速度，再取后者与前者之比。可塑性与 A 的差值在相同训练种子内计算。正常对照使用同一参考时刻。热力图的百分比和下表的离散程度均以训练种子为统计单位。",
mdtable(["条件","可塑性 (%)","A (%)","PPO (%)","可塑性 − A（百分点）","差值为正的种子数"],comp),
"可塑性平均保持率较高的条件："+('、'.join(win) or "无可报告项")+"。较低的条件："+('、'.join(loss) or "无可报告项")+"。前窗均速低于 0.1 m/s 的保持率记为缺失，配对差方向见逐种子记录。两类等权汇总先平均四条腿，再与动作减半等权平均。",
"![模型与未见扰动的保持率](results/retention.png)",
"## 恢复过程",
f"四腿失效等权后，可塑性模型从切换后最初 50 步的 {legs_tail[0]:.3f} m/s 变为最后 50 步的 {legs_tail[1]:.3f} m/s，A 从 {legs_tail[2]:.3f} 变为 {legs_tail[3]:.3f} m/s。比例保持率与扰动后的绝对速度应结合阅读。",
mdtable(["扰动","模型","前窗 m/s","后 0–49","后 50–99","后 100–149","后 150–199","后窗总体 m/s","全回合终止率 (%)"],recovery_rows),
"![可塑性与 A 的配对恢复曲线](results/recovery_es.png)",
"![PPO 恢复曲线](results/recovery_ppo.png)",
"图中每个点保留一个控制步的分辨率，阴影为训练种子间 ±1 个样本标准差。PPO 使用单独纵轴范围，单位相同。",
"## 同回合并排回放",
f"使用首个正式训练种子 {selection['training_seed']} 的左前腿失效条件。各模型按扰动后绝对前进速度（有方向的 m/s）由低到高排序，并列按测试种子排序，再按三模型平均名次选较低中位回合。选中测试种子 **{selection['test_seed']}**，在零基第 **{selection['onset']}** 步（{selection['onset']*dt:.2f} 秒）切换。三个模型的名次依次为 "+'、'.join(str(picked['ranks'][m]) for m in models)+f"，平均名次 {picked['mean_rank']:.2f}。视频直接渲染已保存的姿态，每栏显示各自相对起点的前进位移。该回合仅用于展示，不代替配对统计。",
"[播放三模型并排视频](results/front_left_median.mp4) · [全部候选回合及排序依据](results/video_selection.json)",
"## 局限性与下一步",
f"地面滑动摩擦参数由 {smoke['floor_parameter'][0]} 调到 {smoke['floor_parameter'][1]} 后，地面和足部的接触混合取较大值；第二项验证中的实际接触摩擦和运动轨迹未改变。该条件未进入正式评估。两类可用扰动的结果不能外推至有效的物理参数变化。[动力学验证记录](evidence/smoke/perturbations.json)",
"仅有三个独立训练种子，误差带描述种子间变动，不能据此宣称统计显著或两模型等价。提前终止会同时影响保持率和绝对速度；报告依照冻结规则保留了这些配对。当前比较检验两种完整模型；关闭更新的前向等价检查没有量化可塑性对扰动表现的因果贡献。",
"后续可在独立协议中预先验证有效的物理扰动，增加训练种子，并对同一可塑性检查点做开启与关闭更新的配对消融。",
"[冻结协议](config/protocol.json) · [正式训练审计](evidence/formal/audit.json) · [逐回合配对记录](evidence/paired/episodes.csv) · [逐种子指标](evidence/paired/metrics_by_seed.csv) · [恢复过程数据](evidence/paired/recovery_by_seed.csv)"
]
if budget["es_live_steps"] != 18_000_000:
    parts[0] = "# Origin Zero 小预算流程验证"
    parts.insert(1, f"本报告只验证从头训练到材料生成的流程。每个进化模型每种子训练 {budget['es_live_steps']:,} 步。正式模型的比较见项目根目录的报告。")
(root/"REPORT.md").write_text("\n\n".join(parts)+"\n")
