# HetWAM：异构专家世界模型的设计与改进点

> **项目名：HetWAM**（**Het**erogeneous-expert **W**orld-**A**ction **M**odel）。WAM 家族 lineage：FastWAM → AHA-WAM → **HetWAM**。
> 命名刻意用 "heterogeneous"（异构/尺寸解耦）而非 "asymmetric"，以与 AsyMoT (TwinBrainVLA, `\cite{TwinBrainVLA}`) 的"注意力非对称"撞名拉开——详见 #1。
>
> 场景：以 FastWAM（Wan2.2-based MoT 世界模型）为 baseline，演进为 HetWAM。
> **主线见 [`plan_imagine_fast_wam.md`](./plan_imagine_fast_wam.md)**：一篇 latency–quality Pareto 方法论文——"保留想象却不牺牲速度"。本文档只收录**支撑主线的结构/训练改进点清单**（#1 异构 MoT = 主线的 C2；#2~#6 = recipe / ablation / 地基）。
> 部分改进可从本地 `DiT4DiT/` 直接借鉴，已在表中标注。

---

## TL;DR 优先级（2026-06 更新：已对照同源后继 AHA-WAM 重排）

> **背景**：AHA-WAM 是 FastWAM 的同源后继（同 `wan22`/`MoT`/`prefill_video_cache`，仓库内直接带 `fastwam.py` 与 `distill/fastwam_*`），已实现 history 记忆、chunk 动作、异步 offset、proprio、闭环重观测 editor、蒸馏栈。
> 它把"记忆 / 闭环 / 加速"这些方向几乎占满，**但仍未碰对称专家约束、也未做未来想象**。下面的优先级据此重排。

> **主线已定**：spine = **imagine-fast WAM**（保留想象、不牺牲速度的 Pareto 方法），详见 [`plan_imagine_fast_wam.md`](./plan_imagine_fast_wam.md)。下列改进点全部**服务于该主线**，不再各自当独立贡献。scaling-law 框架已弃用。

1. **C1（主线核心，见 spine 文档）**：imagine-fast 推理——`K_v` 次 video 前向 + 1 次全量 prefill + `K_a` 次 action-only 前向。本文档不展开，只放支撑它的结构件。
2. **#1 → 主线的 C2（支撑贡献，非独立 headline）**：解除专家对称尺寸约束、让 action 专家更小，**放大 C1 "action 便宜 / video 贵"的不对称**、把 Pareto 曲线左移。**取方案 a**（放开 num_layers + #6 稀疏交互），方案 b 仅可选附加消融。AHA-WAM 仍 assert 同构（[`mot.py:176-187`](../../AHA-WAM/src/ahawam/models/wan22/mot.py#L176-L187)），**尺寸非对称这一轴未被占领**；但"注意力非对称"已有 AsyMoT，related work 必须切割（见 #1 正文）。
3. **#6（层间稀疏 joint attention）= C2 的一部分**：非交互层各走独立 self-attention，省交互算力，同时正是"action 专家隔层 attend video"的实现。
4. **#2 + #3（Beta 时间采样 + action repeat）= training recipe**：从 DiT4DiT 搬，提收敛与吞吐，**当 ablation，不当贡献**。
5. **#4 + #5（high-sigma + 掩码一致）= 主线地基**：服务 C1 的少步 rollout 与全量掩码前提，非独立贡献。

论文叙事建议（**单一 thesis**）：
- **中心**：latency–quality Pareto——"保留想象却不牺牲速度的 World-Action Model"（C1 + C2）。
- **上界**：`FastWAMJoint.infer_action`（全 rollout、慢）是 oracle，不是主结果。
- **不当创新点（已被 AHA-WAM 抢占，仅作工程组件复用）**：history 记忆、chunk 动作、异步 offset、proprio、闭环重观测 editor、蒸馏加速。同源 lineage 的 prior art 对新颖性最致命，related work 必须主动划清。

---

## 改进点总览

| # | 改进点 | 痛点 | 借鉴源 | 预训练价值 |
|---|---|---|---|---|
| 1 | 解除 video/action 专家对称尺寸约束 | 强制两专家同 num_layers/num_heads/head_dim，action 专家被迫与 5B+ video 塔同规模 | DiT4DiT action 头仅 DiT-B(768)/DiT-L(1536) | ⭐⭐⭐ |
| 2 | video/action 噪声调度 + 时间采样解耦 + Beta 偏置 | action 时间分布随 video 走，未偏向多步去噪所需高噪声端 | DiT4DiT `Beta(1.5,1.0)` | ⭐⭐⭐ |
| 3 | action repeat 摊薄 backbone 前向 | 昂贵 video 前向每步只喂一次 action 监督，GPU 利用率低 | DiT4DiT `repeated_diffusion_steps=4` | ⭐⭐⭐ |
| 4 | high-sigma 采样策略 | 少步 rollout 首步处极高噪声区，均匀采样几乎采不到 → 欠训 | DiT4DiT high_sigma_strategy | ⭐⭐ |
| 5 | 训练-推理掩码一致 + 显式 future-video 损失 | 方案2 推理前提；塑造 hidden 的预测性 | DiT4DiT `future_video_loss` | ⭐⭐ |
| 6 | 层间稀疏的跨专家 joint attention | mixed attention 每层都做，开销大但跨专家交互未必每层需要 | AsyMoT interaction-frequency 消融 | ⭐⭐⭐ |

---

## AHA-WAM 对照：什么被占了、什么还空着

| FastWAM 可能的改进方向 | AHA-WAM 是否已实现 | 对你的结论 |
|---|---|---|
| 非对称专家尺寸（#1） | ❌ 仍 assert 同构（[`mot.py:176-187`](../../AHA-WAM/src/ahawam/models/wan22/mot.py#L176-L187)） | ✅ **空着，抢占它** |
| 未来想象 / video rollout（方案2） | ❌ 推理 `timestep_video=0`，不 rollout | ✅ **空着**，但需用 editor 对照证明价值 |
| Beta 采样 / action repeat（#2/#3） | 部分（有 per-chunk timestep；未见 DiT4DiT 式 Beta/repeat） | ⚠️ 仍可做，但卖点弱，当训练 trick |
| 长程记忆 / history | ✅ history KV（[`ahawam.py:243-265`](../../AHA-WAM/src/ahawam/models/wan22/ahawam.py#L243-L265)） | ❌ 已抢占，勿当创新 |
| 闭环重观测 | ✅ `LayerwiseChunkKVCacheEditor`（[`mot.py:15-144`](../../AHA-WAM/src/ahawam/models/wan22/mot.py#L15-L144)） | ❌ 已抢占；当方案2 的对照组 |
| 少步动作加速 / 蒸馏 | ✅ `distill/` teacher-student-ODE | ❌ 已抢占；可复用其 student |
| chunk 动作 / 异步 offset / proprio | ✅ 全有 | ❌ 已抢占 |

**可直接复用的 AHA-WAM 工程组件**（搬进 codebase，不当论文创新）：editor 的 zero-init 门控残差 delta、history KV 的 padding-aware causal frame mask、蒸馏栈、`rollout_action_prior_only` 的 capture 逻辑。

---

## #1 解除 video/action 专家的对称尺寸强约束 ⭐⭐⭐

> **定位（已重排）**：#1 = 主线 [`plan_imagine_fast_wam.md`](./plan_imagine_fast_wam.md) 的 **C2**，服务于 imagine-fast 的成本预算，**不是独立 headline**。因此**取低风险的方案 a**（放开 num_layers + 隔层稀疏交互）；方案 b（head_dim 解耦）仅当"能否更省"的可选附加消融——理由：head_dim 解耦的复杂度只有当"尺寸解耦"本身是 headline 时才值得，而本文 headline 是 C1。

### 痛点
当前 MoT 在两处硬性要求两个专家完全同构：

- [`fastwam.py:140-145`](../src/fastwam/models/wan22/fastwam.py)：构造时 assert `action_expert.num_heads == video_expert.num_heads`、`attn_head_dim` 相等、`len(blocks)` 相等。
- [`mot.py:37-51`](../src/fastwam/models/wan22/mot.py)：MoT 初始化再次 assert 所有专家同 `num_layers / num_heads / attn_head_dim`。

后果：预训练时 video 塔要 scale 到 5B+，却被迫拖着一个**同样深、同样宽**的 action 专家。动作信号维度低、序列短，根本不需要这个体量——**算力极度浪费，且无法独立研究 action / video 各自的 scaling law**。

### 对照 DiT4DiT / AHA-WAM
- DiT4DiT 的 action 头只有 DiT-B(768 dim / 12 head) 或 DiT-L(1536 dim / 32 head)（[`ActionDiT.py:211-214`](../../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py)），远小于 backbone，且通过单向 cross-attention 对齐维度——证明 action 头本就不需要与 video 塔同规模。
- **AHA-WAM 作为同源后继，仍然保留了这个对称约束**（[`mot.py:176-187`](../../AHA-WAM/src/ahawam/models/wan22/mot.py#L176-L187) 仍 assert 两专家同 num_layers/num_heads/attn_head_dim）。即整条 lineage 都没解决它——这是 C2 作为主线成本搭档的干净立足点（尺寸非对称这一轴未被占领）。

### ⚠️ 与 AsyMoT (TwinBrainVLA, arXiv 2601.14133, `\cite{TwinBrainVLA}`) 的边界划分（related work 必读）
该论文机制名为 **Asymmetric Mixture-of-Transformers (AsyMoT)**，与本节"非对称专家"撞名，是 #1 新颖性的头号威胁，必须在 related work 主动切割：
- **它的"非对称"是注意力方向 + 梯度流的非对称**（冻结 generalist 左脑 + 可训 specialist 右脑，右脑 Q attend `[sg(K_L);K_R]`，左脑只 attend 自己），**两塔完全同构（同尺寸）**，目的是防 VLM 灾难性遗忘。
- **我们的"非对称"是专家尺寸的非对称**（小 action 专家 + 大 video 塔），目的是算力效率与各自独立 scaling law。两者正交。
- 关键：AsyMoT 的 `K_joint=[sg(K_L);K_R]` 沿序列维拼接，**仍要求两塔 head_dim 一致**——它靠"两塔同构"绕开了 head_dim 解耦问题，**并未、也无法直接解决方案 b 要解决的跨专家 head_dim 不一致下的 joint attention**。
- **命名建议**：考虑把卖点改称 **size-asymmetric / heterogeneous experts / expert-size decoupling**，从命名上与 AsyMoT 拉开。TL;DR 里"唯一干净未被占领"应软化为"尺寸非对称这一轴未被占领；注意力非对称已有 AsyMoT，需切割"。

### 改法
约束的根因是 mixed attention 把两专家的 Q/K/V 直接拼接，要求 head 维度一致。要解耦需在 attention 处做桥接：

- **方案 a（保 head_dim 一致，解耦深度/宽度的最小改动）**：只放开 `num_layers`（让 action 专家更浅，跨层共享或跳层 attend video）与每层是否参与 mixed attention。
  - **经验背书**：AsyMoT 的 interaction-frequency 消融（间隔 $k$ 才做一次 joint attention）显示 joint attention 不必每层都做——Qwen2.5: k=0→58.4 / **k=1→59.4** / k=8→55.9；Qwen3: k=0→64.5 / **k=2→66.7** / k=8→61.9（隔 1~2 层反而更好，隔 8 层也只掉 2~4 分）。即"action 专家不必每层与 video 塔交互"是被验证过的，可理直气壮砍 action 分支深度/算力。详见 #6。
- **方案 b（彻底解耦）**：两专家各自 head_dim，在 mixed attention 前对 action 的 K/V 做一层线性投影到 video 的 head_dim 空间再拼接（类似 cross-attn 的 kv 投影），attention 后投影回各自维度。工作量集中在 [`mot.py`](../src/fastwam/models/wan22/mot.py) 的 `prefill_video_cache` / `forward_action_with_video_cache`。
  - **降本变体（借 AsyMoT 单向桥）**：若接受 action→video 单向 attend，head_dim 解耦只需**单侧**投影（把 video 的 K/V 投到 action 的 head_dim 空间，或反之），双向投影的工作量与瓶颈风险减半。代价是放弃 video→action 的反向 attention，需评估对世界模型表达力的影响。

> 风险：mixed attention 是 FastWAM 表达力来源，改动需保证双向梯度互通不被投影瓶颈削弱。建议先做方案 a 验证 scaling 收益，再评估方案 b。
>
> **scaling-law 解耦消融（借 AsyMoT 的 stop-gradient 思路）**：当前双向 mixed attention 下，action 分支的高方差梯度会回灌进大 video 塔，使 action / video 的 scaling law 互相污染、无法干净归因。可设一组消融：action 查 video 时用 `sg(K_v, V_v)`——**前向条件照常流动（action 仍能看 video），只切断 action→video 的梯度**——让 video 塔表征/scaling 不被 action 分支扰动。⚠️ 世界模型本质需要 action 条件化 video，因此只能切**梯度**、不能切**前向**；且这与"双向梯度互通是表达力来源"恰是对立假设，应作为对照实验而非默认采纳。

---

## #2 噪声调度解耦 + Beta 偏置时间采样 ⭐⭐⭐

### 痛点
FastWAM 训练时 video timestep 随机采样（[`fastwam.py:459`](../src/fastwam/models/wan22/fastwam.py)），action 时间分布与之耦合。动作需要多步去噪，应当**偏向高噪声端**多采样以强化去噪起点的表现。

### 对照 DiT4DiT
- 时间采样用 `Beta(noise_beta_alpha=1.5, noise_beta_beta=1.0)`，再除以 `noise_s=0.999`（[`ActionDiT.py:256-262`](../../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py)）——把采样偏向高噪声。
- action 与 video 的噪声调度天然独立（两塔分离）。

### 改法
- 为 action 流引入独立的 Beta 时间采样器，与 video 调度解耦。
- video 侧维持现状或同样可调 logit-normal 偏置。
- 纯训练侧改动，可直接搬 `sample_time`（[`ActionDiT.py:260-262`](../../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py)）逻辑。

---

## #3 action repeat 摊薄 backbone 前向 ⭐⭐⭐

### 痛点
预训练时 video（backbone）前向是算力大头，而每个 batch 只对其产生一次 action 监督，GPU 利用率低。

### 对照 DiT4DiT
`repeated_diffusion_steps=4`（[`DiT4DiT.py:153-168`](../../DiT4DiT/DiT4DiT/model/framework/DiT4DiT.py)）：对同一份 video hidden，把 action target / hidden / mask `repeat(R,1,1)`，一次昂贵 video 前向喂 R 个不同 action 噪声样本的监督（思路源自 CogACT）。

### 改法
- 在 `training_loss`（[`fastwam.py:448-568`](../src/fastwam/models/wan22/fastwam.py)）中，对 action 分支引入 `repeated_diffusion_steps`：复用同一份 video 表征/KV，重复采 R 组 action 噪声与时间，叠加 loss。
- **纯赚吞吐**，scale 越大收益越大；注意与 #1（action 专家更小）协同时显存/算力账更划算。

---

## #4 high-sigma 采样策略 ⭐⭐

### 痛点
少步 rollout（方案2）或少步动作去噪时，**首步处于极高噪声区**；均匀/常规采样几乎采不到该区，导致欠训，少步推理质量差。

### 对照 DiT4DiT
`high_sigma_strategy`（`Cosmos25.py:761-765`，世界模型 FM 损失内）强制一小撮样本落到极高 σ，专门强化高噪声区。

### 改法
- 在 video（和/或 action）时间采样中，以小概率 `p` 强制 timestep 落入 [σ_high, 1]。
- 与方案2 的少步 rollout 强相关：只有少步推理才依赖高噪声区表现，单独做意义有限。

---

## #5 训练-推理掩码一致 + 显式 future-video 损失 ⭐⭐

### 痛点 / 定位
这是 [方案2](./plan_predictive_video_conditioning.md) 能成立的**地基**，不单独算贡献点：

- 方案2 推理要求 action attend **全量 video**，必须用 `FastWAMJoint` 全量掩码（[`fastwam_joint.py:29-49`](../src/fastwam/models/wan22/fastwam_joint.py)）训练的 checkpoint，否则注意力分布失配。
- 基座 `FastWAM` 用首帧-only 掩码（[`fastwam.py:404-406`](../src/fastwam/models/wan22/fastwam.py)），其 checkpoint 不可直接用于方案2。

### 可选增强
- DiT4DiT 的 `future_video_loss`（flow-matching，`Cosmos25.py:705-802`）显式塑造 hidden 的未来预测性。FastWAM 的 `loss_video` 本身已是视频 FM 目标，已具备该性质，优先级低。

---

## #6 层间稀疏的跨专家 joint attention ⭐⭐⭐

### 痛点
FastWAM 的 mixed attention 每层都拼接两专家的 Q/K/V 做 joint attention，是 attention 开销的大头。但跨专家交互**未必每层都需要**。

### 对照 AsyMoT (TwinBrainVLA, `\cite{TwinBrainVLA}`)
其 interaction-frequency 消融把 joint attention 按间隔 $k$ 稀疏化（每 $k$ 层才交互一次，非交互层走独立 self-attention）：

| Interval $k$ | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 58.4 | **59.4** | 57.4 | 56.5 | 55.9 |
| Qwen3-VL-4B | 64.5 | 64.1 | **66.7** | 62.5 | 61.9 |

结论：隔 1~2 层做一次反而更好，隔 8 层也只掉 2~4 分——跨专家 attention 可大幅稀疏。

### 改法
- 在 [`mot.py`](../src/fastwam/models/wan22/mot.py) 的 `prefill_video_cache` / `forward_action_with_video_cache` 加 `joint_attn_every_k` 配置：非交互层两专家各走独立 self-attention，只在每 $k$ 层做 video↔action 的 joint attention。
- **双重收益**：① 即使不动专家尺寸，也直接省 attention 算力（近乎零风险的工程改进，可与 #2/#3 并列"免费午餐"）；② 与 #1 方案 a 协同——稀疏交互正是"action 专家跳层 attend video"的实现，是其经验背书。

> 注意：FastWAM 是双向 mixed attention，稀疏化需对两专家对称处理；与 #1 一起做时，"哪些层交互"和"action 专家多深"两个超参应联合搜索。

---

## 实验 / 验证建议

- **#1**：固定总参数预算，对比"对称专家"vs"小 action 专家 + 大 video 塔"在下游成功率与训练吞吐；画 action / video 各自 scaling law。**关键消融**：对比双向 mixed attention vs `sg(K_v,V_v)`（切断 action→video 梯度、保留前向条件），验证梯度解耦能否让两条 scaling law 干净归因。
- **#2 #3 #6**：训练曲线（收敛步数、最终 loss）与吞吐（samples/sec、GPU util）对比，作为消融。#6 额外扫 `joint_attn_every_k ∈ {0,1,2,4,8}`，对照 AsyMoT 表看世界模型场景下的拐点；与 #1 联合时联合搜索"交互层数 × action 专家深度"。
- **方案2 + #4 + #5**：消融 K_v ∈ {0..4} 看动作精度拐点；在 RoboTwin（`third_party/RoboTwin`）等评测验证 imagination 的 zero-shot 收益。

---

## 附：DiT4DiT 可直接复用清单

| DiT4DiT 组件 | 位置 | 对应改进 |
|---|---|---|
| `Beta(1.5,1.0)` 时间采样 `sample_time` | `ActionDiT.py:256-262` | #2 |
| `repeated_diffusion_steps` | `DiT4DiT.py:153-168` | #3 |
| `high_sigma_strategy` | `Cosmos25.py:761-765` | #4 |
| `future_video_loss`（FM） | `Cosmos25.py:705-802` | #5 |
| 小 action 头（DiT-B/L） | `ActionDiT.py:211-214` | #1（佐证 action 头无需大） |

## 附：AsyMoT (TwinBrainVLA, arXiv 2601.14133, `\cite{TwinBrainVLA}`) 可借鉴清单

| AsyMoT 思路 | 用途 | 对应改进 |
|---|---|---|
| interaction-frequency 消融（间隔 $k$ 稀疏 joint attention） | 跨专家 attention 可大幅稀疏 | #6（独立改进）+ #1 方案 a（经验背书） |
| `sg(K,V)` 切断被 attend 塔的梯度 | 保护大 video 塔表征，解耦 scaling law | #1 关键消融（仅切梯度、保前向） |
| 单向 joint attention 桥 | head_dim 解耦只需单侧投影 | #1 方案 b 降本变体 |
| 冻结 anchor / 防遗忘 / co-training / Twin-to-One | **不适用**（问题域不同 / 已被 AHA-WAM 占据） | — |

