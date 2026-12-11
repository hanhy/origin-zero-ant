<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mascot-dark.png">
    <img src="assets/mascot.png" width="220" alt="Origin Zero 的黑白短发眼镜头像">
  </picture>
</p>

<h1 align="center">Origin Zero</h1>

<p align="center"><em>一条腿突然失去驱动力，它还能走多远？</em></p>

<p align="center">
  <a href="config/protocol.json"><img src="https://img.shields.io/badge/environment-Brax_Ant-111111?style=flat-square" alt="环境：Brax Ant"></a>
  <a href="evidence/formal/audit.json"><img src="https://img.shields.io/badge/training_seeds-3-111111?style=flat-square" alt="3 个独立训练种子"></a>
  <a href="evidence/reproduction/index.json"><img src="https://img.shields.io/badge/paired_episodes-1080-111111?style=flat-square" alt="1,080 个配对回合"></a>
</p>

<p align="center">
  <a href="REPORT.md"><img src="assets/experiment-banner.png" width="880" alt="首轮 Ant 实验：9 个最终模型，6 个评估条件，1,080 个配对回合"></a>
</p>

<p align="center">
  <strong>右后腿失效，速度保持率领先 18.18 个百分点。两类扰动等权，落后 2.64 个百分点。</strong><br>
  <em>可塑性模型与同结构固定权重模型 A 配对比较。每个种子各训练 1,800 万个有效步。</em>
</p>

<p align="center">
  <a href="OriginZero_Ant_Report/成果短片/OriginZero_成果短片.mp4">107 秒看实验</a> ·
  <a href="REPORT.md">完整报告</a> ·
  <a href="evidence/paired/episodes.csv">逐回合数据</a>
</p>

---

## 看它走

第 529 步，左前腿的两个电机同时失去驱动力。从左到右依次是可塑性模型、固定权重基线 A 和 PPO。三者使用同一个测试种子。点击画面播放完整回合，观察每栏下方的累计位移。

[![左前腿失效时，可塑性模型、固定权重基线和 PPO 在同一回合的并排画面](OriginZero_Ant_Report/screenshots/step_529.png)](results/front_left_median.mp4)

---

拓扑数智的 Origin Zero 在探索一个问题：**让神经网络边走边改自己的连接，能帮它扛住训练中从未见过的故障吗？** 我们让两个同结构的前馈网络只在正常环境里学走路，每个种子各给 1,800 万个有效环境步。一个在回合中按突触两端的活动更新权重，另一个保持权重固定。另设按墙钟配平的 Brax PPO，衡量同等训练时间下梯度方法能走多快。

## 实验数字

右后腿失效时，可塑性模型保留了 **44.57%** 的原速度，固定权重基线 A 保留 **26.40%**。三个独立训练种子，三个配对差全部为正。换成所有动作幅度减半，优势反转。

| 未见扰动 | 可塑性保持率 | A 保持率 | 可塑性 − A，百分点 |
|---|---:|---:|---:|
| 右后腿失效 | 44.57% | 26.40% | +18.18 ± 3.91 |
| 四条腿分别失效，等权平均 | 34.84% | 31.08% | +3.76 ± 15.53 |
| 所有动作幅度减半 | 55.34% | 64.38% | −9.03 ± 13.30 |
| 两类有效扰动等权 | **45.09%** | **47.73%** | **−2.64 ± 6.02** |

每个训练种子、每个条件使用相同的 20 个测试回合。保持率用扰动后 200 步均速除以扰动前 100 步均速；提前终止后的步数计零位移。配对差先按种子计算，再取均值和样本标准差。两类等权后的结果尚未显示可塑性有总体优势。地面摩擦调整未改变实际接触条件，物理参数类扰动仍待验证。[完整分条件数据](evidence/paired/metrics_by_seed.csv)

![扰动前后的速度恢复曲线，阴影为训练种子间一个样本标准差](results/recovery_es.png)

## 权重在什么时候起作用？

把同一检查点在同一时刻分成两路，一路继续更新，一路冻结。五种有效扰动中，每种都只有 **1/3 个训练种子**在继续更新时走得更快。故障前更新的作用更明显：切换前均速从 **0.405 提高到 0.605 m/s**；两类扰动等权后，故障后绝对速度也更高，但保留的速度比例更低。

在故障时交叉互换权重后，方向差异仍然存在。保持身体状态相同，学到的权重对左前腿失效的平均贡献为 **+0.0590 m/s**，对右前腿失效为 **−0.0314 m/s**。三个种子的权重贡献都从正转负。身体状态也影响结果，种子间差异更大。[机制实验总结与数据入口](evidence/ablation/README.md)

## 正常走路的代价

正常测试均速分别为可塑性 **0.584 m/s**、A **0.559 m/s**、PPO **3.023 m/s**。在训练预算内达到验证均速 0.5 m/s 的种子数，分别为 **2/3、3/3、3/3**。PPO 在两类扰动下的绝对前进速度也最高。速度保持率与实际走得多快，回答的是两个不同的问题。[模型汇总表](results/summary.csv) · [训练曲线](results/training.png)

## 复现

从任意一行逐回合数据出发，都能找到训练种子、测试种子、扰动时刻及前后窗速度。原机用九个最终检查点重跑后，54 份轨迹 NPZ 和 54 份解压后的逐步 CSV 与首轮逐字节一致。回放按三个模型的平均名次选取左前腿失效的中位回合。[逐回合数据](evidence/paired/episodes.csv) · [检查点清单](evidence/paired/manifest.json) · [视频选样](results/video_selection.json) · [复现核验](evidence/reproduction/index.json)

在与原实验兼容的 Linux / NVIDIA CUDA 环境中，从仓库根目录运行。原机使用 Python 3.12、JAX、Brax MJX、evosax，以及 FFmpeg、EGL 和 DejaVu Sans 渲染视频。每次执行都会写入独立的输出目录。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r evidence/requirements.txt

# 用九个正式检查点重新评估，生成图、视频和报告
.venv/bin/python scripts/reproduce.py replay

# 从头训练至交付；附加 --small 可运行已验证的小预算流程
.venv/bin/python scripts/reproduce.py train
```
