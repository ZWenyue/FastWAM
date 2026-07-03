# Imagine-Fast WAM：保留想象、不牺牲速度的 World-Action Model

> **一句话主张**：FastWAM 为了推理速度把"想象未来"**整条砍掉**、退化成 reactive 策略；`FastWAMJoint` 保留了想象但**每步全量 MoT、慢**。本工作证明这个"要快就得砍想象"的 trade-off **是不必要的**——用一套 **imagine-fast 推理机制（C1）+ 异构 MoT（C2）**，在 **latency–quality 的 Pareto 前沿**上以接近 reactive 的成本找回充分想象的收益。
>
> **这是一篇 efficiency–quality Pareto 的方法论文**，不是"想象有没有价值"的纯科学对照。`FastWAMJoint.infer_action`（全 rollout、慢）是 **oracle 上界**、不是主结果；主角是 C1+C2；主图是 **K_v 想象粒度连续谱下的 Pareto 曲线**。
>
> 命名沿用 WAM lineage：FastWAM → AHA-WAM → **HetWAM / Imagine-Fast WAM**。
> 本文档是新的 spine 文档；早期设计（以"推理加速 / 科学对照"为框架）保留在 [plan_predictive_video_conditioning.md](plan_predictive_video_conditioning.md)，仅作历史参考。

---

## 0. TL;DR：两个贡献 + 一条把它们焊死的因果链

| | 贡献 | 一句话 | 攻击成本的哪一侧 |
|---|---|---|---|
| **C1** | Imagine-fast 推理机制 | `K_v` 次全量 video 前向 + 1 次全量 video prefill + `K_a` 次 **action-only** 前向；`K_v ≪ K_a` 且 action 序列远短于 video 序列 → 砍掉大部分 video 侧 FLOPs | **video 侧**（少步 rollout + KV 复用） |
| **C2** | 异构 MoT（小 action 专家） | 放开两专家对称尺寸约束，action 专家更浅 + 跨专家 joint attention 隔层稀疏 | **action 侧 + 交互侧** |

**因果胶水（intro/method 接缝必写）**：C1 的整个前提是 **action 便宜、video 贵**（所以 video 只跑 `K_v` 步、action 跑 `K_a` 步）。**C2 正是在放大这个不对称**——它把"便宜的那一侧"做得更便宜，于是同一 latency 预算下能跑更多 action 步、或把整条 Pareto 曲线往左推。C2 不是"顺手把模型改小"，而是 **C1 的成本结构决定的自然搭档**。

**想象的语义（正文必须主动声明）**：本工作想象的是 **action-agnostic 的"未来先验"**——video KV 在 action 循环开始前冻结，最终动作影响不了被想象的未来。它比 reactive（只看当前帧）多了一段"对场景 + 指令的未来外推"，动作读取它。**这不是 MPC 式 action-conditioned rollout**；后者（方案 B）列入 [§12 Limitations & Future Work](#12-limitations--future-work)。

---

## 1. 背景与动机：lineage 把想象丢了两次

FastWAM 当前把 world model 的预测信号丢了两次：

1. **`infer_action` 根本不 rollout 视频。** 见 [fastwam.py:998-1022](src/fastwam/models/wan22/fastwam.py#L998-L1022)：`video_pre` 输入只有首帧、`timestep_video=0`（干净），`prefill_video_cache` 只缓存这一帧的 KV，动作循环全程只读首帧。未来视频从未生成，动作退化为"首帧 + 指令"的反应式策略。
2. **`infer_joint` 即使 rollout 了视频，动作也被掩码挡住看不到未来帧。** 见 `_build_mot_attention_mask`（[fastwam.py:404-406](src/fastwam/models/wan22/fastwam.py#L404-L406)）：action query 只能 attend video 首帧 token，未来帧全被屏蔽。这也解释了 [fastwam.py:893-898](src/fastwam/models/wan22/fastwam.py#L893-L898) 的 assert —— 它**期望** `infer_joint` 与 `infer_action` 给出相同动作，从 world model 视角这恰恰说明"想象未来"对动作毫无贡献。

**根因**：`infer_action` 的 KV-cache 提速，前提就是动作只依赖首帧视频。**FastWAM 是用"砍掉对未来的依赖"换来了廉价推理。**

**同源后继 AHA-WAM 走的是另一条效率路线**：推理仍不 rollout（`timestep_video=0`），靠 `LayerwiseChunkKVCacheEditor`（每 chunk 用**新观测**编辑首帧 video KV，[../AHA-WAM/src/ahawam/models/wan22/mot.py:15-144](../AHA-WAM/src/ahawam/models/wan22/mot.py#L15-L144)）+ history KV 记忆。即 AHA-WAM 选择**"重观测现在"而非"想象未来"**。

> 结论：整条 lineage 里，**没有人保留想象却不牺牲速度**——FastWAM 直接砍，AHA-WAM 用重观测绕开。这正是本工作的空位。

---

## 2. 现有路径定位与本方案的空位

| 路径 | 掩码 action→video | video rollout | 动作成本 | 想象 | 角色 |
|---|---|---|---|---|---|
| `FastWAM.infer_action` | 仅首帧 | 否 | 廉价（KV-cache 一次 prefill） | ❌ 无 | **下界 baseline（reactive）** |
| `FastWAM.infer_joint` | 仅首帧 | 是 | 昂贵（每步全量 MoT） | ❌ 生成但被掩码屏蔽 | 反例 |
| `FastWAMJoint.infer_action` | **全部 video** | 是（步数锁定，[fastwam_joint.py:210-232](src/fastwam/models/wan22/fastwam_joint.py#L210-L232)） | 昂贵（无 KV 复用） | ✅ 充分 | **oracle 上界（不是主结果）** |
| AHA-WAM editor | 首帧 + 每 chunk 门控 delta | 否（重观测） | 廉价 | △ 重观测现在 | **另一种便宜方法（对照）** |
| **本工作（C1+C2）** | **全部 video** | **少步（K_v）** | **廉价（K_v 次 video + K_a 次 action-only）** | ✅ **action-agnostic 未来先验** | **主角** |

**要填的空位**：拿到 `FastWAMJoint` 的正确条件（action attend 全部 video），同时把 KV-cache 提速接回来——即 **Joint 掩码 + 少步 video rollout + 一次性全量 video KV 缓存 + action 多步廉价去噪**，再用异构 MoT 把成本进一步压低。

---

## 3. 贡献 C1：Imagine-fast 推理机制

借鉴 DiT4DiT 的洞察：视频塔不需要被充分去噪到高质量画面，动作需要的只是**对未来的预测性特征**。FastWAM 的对应改造（保留双向 MoT，不退回单向 cross-attn）分三阶段：

```
阶段 A：视频少步 rollout（K_v 步，K_v ≪ K_a）
        latents_video 从纯噪声出发跑 K_v 步去噪，得到"对未来有预测性"的
        video latent 序列（含未来帧，非纯噪声）。每步重置首帧为干净 first_frame_latents。

阶段 B：一次性 prefill 全量 video KV
        对阶段 A 末态完整 video 序列（首帧 + 未来帧）做一次 MoT video 前向，
        逐层缓存 K/V（扩展现有 prefill_video_cache 使其缓存全序列而非仅首帧）。

阶段 C：动作多步廉价去噪（K_a 步）
        action 循环复用阶段 B 的冻结全量 video KV，attend 全部 video token（Joint 掩码），
        每步只重算 action 自身的 Q/K/V。
```

**成本对比**（video 序列长 `Sv`、动作步数 `K_a`、视频步数 `K_v`）：

- `FastWAMJoint.infer_action`：`K_a` 次全量 MoT 前向（video+action 每步都重算）。
- **本工作**：`K_v` 次全量 video 前向 + 1 次全量 video prefill + `K_a` 次 **action-only** 前向。
- 当 `K_v ≪ K_a` 且 action 序列远短于 video 序列时，省下大部分 video 侧 FLOPs。

> 与 DiT4DiT 的差异：DiT4DiT 的 video 是 detach 冻结的**单向**条件；本工作的 video KV 来自**联合训练的双向 MoT**，保留双向梯度互通带来的 world model 质量。

**K_v 是想象的"粒度旋钮"**：`K_v=0` 退化为 reactive（仅首帧），`K_v=1` 对应"隐式单步想象"（DiT4DiT 式 step-0 hidden），`K_v` 大逼近 `FastWAMJoint` 上界。这条连续谱正是主图（[§9](#9-实验设计)）。

---

## 4. 贡献 C2：异构 MoT（小 action 专家）

### 4.1 痛点
当前 MoT 在两处硬性要求两专家完全同构：构造时 assert（[fastwam.py:140-145](src/fastwam/models/wan22/fastwam.py#L140-L145)）、MoT 初始化再次 assert 同 `num_layers/num_heads/attn_head_dim`（[mot.py:37-51](src/fastwam/models/wan22/mot.py#L37-L51)）。后果：video 塔一旦放大，被迫拖着一个同样深、同样宽的 action 专家。动作信号维度低、序列短，根本不需要这个体量。

### 4.2 采用方案 a（放开深度 + 稀疏交互），**不做**方案 b
> **定死的原则**：head_dim 解耦（方案 b：跨专家投影桥）的复杂度，只有当"专家尺寸解耦"本身是 **headline 科学贡献**时才值得。本文 headline 是 C1 的 imagine-fast，异构是它的**成本搭档** → 取可靠的**方案 a**。

- **方案 a**：只放开 `num_layers`（action 专家更浅），保持 `head_dim` 一致；跨专家 joint attention **隔层稀疏**（每 `k` 层才做一次 video↔action 交互，非交互层各走独立 self-attention）。工作量集中在 [mot.py](src/fastwam/models/wan22/mot.py) 的 `prefill_video_cache` / `forward_action_with_video_cache`，加 `joint_attn_every_k` 配置。
- **经验背书**：AsyMoT 的 interaction-frequency 消融显示 joint attention 不必每层都做（隔 1~2 层反而更好，隔 8 层也只掉 2~4 分，见 [§10](#10-related-work-定位)）。即"action 专家不必每层与 video 塔交互"是被验证过的，可理直气壮砍 action 分支深度/算力。
- **方案 b 仅作可选附加消融**："能不能更省"——不进主线关键路径，避免新结构风险污染 C1 主实验。

### 4.3 对照佐证
DiT4DiT 的 action 头只有 DiT-B(768)/DiT-L(1536)（[../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py:211-214](../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py#L211-L214)），远小于 backbone——证明 action 头本就不需要与 video 塔同规模。

---

## 5. C1 × C2：为什么它们必须在同一篇论文里

C1 决定了成本结构是"video 贵、action 便宜"；C2 把便宜的一侧做得更便宜：

- **action-only 前向变便宜**（阶段 C 的 `K_a` 步）：action 专家更浅 → 每步 FLOPs 更低 → 同 latency 下能跑更多 `K_a`，或直接降延迟。
- **交互成本变便宜**（阶段 B/C 的 joint attention）：隔层稀疏 → mixed attention 开销大幅下降。
- **net 效果**：C2 把 C1 的 Pareto 曲线整体左移。两者共享同一个成本预算，是同一枚硬币的两面。

> 主图上应能看到：单独 C1 已优于 reactive；C1+C2 在**相同下游成功率**下 latency 更低（或相同 latency 下成功率更高）。

---

## 6. 想象的语义：action-agnostic 未来先验（决定性声明）

**本工作的想象是 action-agnostic 的。** 阶段 A 的 video rollout 在动作成形之前进行，阶段 B 之后 video KV 冻结，因此**最终动作影响不了被想象的未来**。这意味着：

- 模型想象的是"给定场景 + 指令，未来**大概**会怎样"的**先验外推**，动作从这段外推里读取时序/预判信息。
- 它**严格强于 reactive**（reactive 只看当前帧、零未来信息），但**不是** MPC 式"若执行动作 a 则未来为 s′"的 action-conditioned rollout。

这一点必须在 method 正文主动写清楚，别让 reviewer 替你发现。action-conditioned 想象（方案 B）作为 future work，见 [§12](#12-limitations--future-work)。

---

## 7. 训练侧前提（决定性）

**推理要求 action attend 全部 video → 模型必须在训练时就学过 action→全量 video 注意力。**

- 基座 `FastWAM` 用首帧-only 掩码（[fastwam.py:404-406](src/fastwam/models/wan22/fastwam.py#L404-L406)）训练，其 checkpoint 跑本方案会注意力分布失配，**不可直接用**。
- `FastWAMJoint` 重写了 `_build_mot_attention_mask`（[fastwam_joint.py:29-49](src/fastwam/models/wan22/fastwam_joint.py#L29-L49)），训练时 action 已 attend 全部（带噪）video。**本方案应基于 FastWAMJoint 训练/微调的 checkpoint。**
- 训练时 video timestep 随机采样（[fastwam.py:459](src/fastwam/models/wan22/fastwam.py#L459)），动作见过各噪声等级的 video；推理少步 rollout 的 video 落在训练分布内，无需额外训练改动即可对齐。

**可选训练增强（低优先）**：
- 独立的 Beta 时间采样偏向高噪声端（借 DiT4DiT `Beta(1.5,1.0)`，[../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py:256-262](../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py#L256-L262)）。
- `repeated_diffusion_steps`：一次昂贵 video 前向喂 R 组 action 噪声监督（[../DiT4DiT/DiT4DiT/model/framework/DiT4DiT.py:153-168](../DiT4DiT/DiT4DiT/model/framework/DiT4DiT.py#L153-L168)），提吞吐。
- high-sigma 采样：强制一小撮样本落到极高 σ，强化少步 rollout 首步所处的高噪声区（只有少步推理才依赖此区，与 C1 强相关）。

> 这几项是 **training recipe / ablation，不是贡献点**，related work 里勿暗示为原创。

---

## 8. 推理侧改造细节与代码改动点

新增方法建议放在 `FastWAMJoint`（命名如 `infer_action_fast`）：

- **阶段 A**：复用 `infer_video_scheduler.build_inference_schedule(num_inference_steps=K_v)`；循环内推进 `latents_video`，每步重置首帧 `latents_video[:, :, 0:1] = first_frame_latents`。参数 `num_video_steps`(K_v, 建议 1~4) 与 `num_action_steps`(K_a, ≥20) **解耦**。
- **阶段 B**：`prefill_video_cache`（[mot.py:257-341](src/fastwam/models/wan22/mot.py#L257-L341)）已能对任意 video 序列逐层缓存 K/V；改为传入阶段 A 的**完整序列**（而非仅首帧），`video_attention_mask` 用全序列版本。**prefill 用的 `t_mod` 必须与阶段 A 末步 timestep 一致**（而非 0）。
- **阶段 C**：复用 `forward_action_with_video_cache`（[mot.py:343-445](src/fastwam/models/wan22/mot.py#L343-L445)），它已支持 action 拼接 `[k_video, k_action]` 做 mixed attention；`_predict_action_noise_with_cache`（[fastwam.py:694-723](src/fastwam/models/wan22/fastwam.py#L694-L723)）已透传 `attention_mask`。**关键**：`attention_mask` 必须是 `FastWAMJoint` 的全量版本，`video_seq_len` 改为全序列长度。

| 文件 | 改动 | 说明 |
|---|---|---|
| [fastwam_joint.py](src/fastwam/models/wan22/fastwam_joint.py) | 新增 `infer_action_fast`（C1 核心） | 阶段 A/B/C 串联，解耦 K_v / K_a |
| [mot.py](src/fastwam/models/wan22/mot.py) `prefill_video_cache` | 支持非首帧 timestep 的全序列 prefill | 确认 `video_t_mod` 用 rollout 末步 timestep |
| [mot.py](src/fastwam/models/wan22/mot.py) `forward_action_with_video_cache` | 加 `joint_attn_every_k`（C2 方案 a 稀疏交互） | 非交互层两专家各走独立 self-attention |
| [mot.py](src/fastwam/models/wan22/mot.py) 构造 / init | 放开 `num_layers` 对称 assert（C2） | 保持 head_dim 一致（方案 a） |
| [fastwam.py](src/fastwam/models/wan22/fastwam.py) `_predict_action_noise_with_cache` | 确认全量掩码透传 / 参数化 | 注意 `video_seq_len`、`attention_mask` 来源 |
| 配置 | `num_video_steps`/`num_action_steps`/`joint_attn_every_k`/`action_expert_num_layers` | 解耦步数与结构 |

> [fastwam_idm.py](src/fastwam/models/wan22/fastwam_idm.py)（逆动力学变体）不在范围内，但其掩码构造可参考。

---

## 9. 实验设计

### 9.1 主图：latency–quality Pareto（论文核心图）
- **横轴** end-to-end latency / FLOPs（相同 `K_a`、相同硬件），**纵轴**下游成功率。
- **点**：reactive `FastWAM.infer_action`（下界）、`FastWAMJoint.infer_action`（oracle 上界）、AHA-WAM editor（另一便宜方法）、**本工作沿 `K_v` 扫出的曲线**（C1）、**C1+C2**。
- **卖点**：本工作曲线在**接近 reactive 的成本处逼近上界**；C1+C2 相对 C1 整条左移。

### 9.2 想象粒度连续谱（回答"想象需要多显式？"）
扫 `K_v ∈ {0(reactive), 1(隐式), 2, 3, 4, ...}` 看动作精度 vs 延迟拐点。若 `K_v=1` 的隐式 hidden 已接近大 `K_v` 全 rollout，说明"廉价隐式想象足够"——本身即有价值的结论。`K_v=1` ≈ DiT4DiT step-0 hidden：核心差异是**必须扩出未来帧 slot**（首帧干净 + K 个高噪声未来帧，靠 video DiT 的 `seperated_timestep` 逐 token 时间步支持，[../AHA-WAM/src/ahawam/models/wan22/wan_video_dit.py:557-564](../AHA-WAM/src/ahawam/models/wan22/wan_video_dit.py#L557-L564)）。

### 9.3 baseline 与对照的定位（避免 confound）
- **上界校准**：固定 seed，本工作（K_v 大、K_a 大）应逼近 `FastWAMJoint.infer_action`，证明机制正确、天花板存在。
- **下界**：reactive `FastWAM.infer_action`，本工作的核心对手。
- **AHA-WAM editor（re-observe）= 另一种便宜方法**，与本工作在 Pareto 图上并列比较即可。
  > ⚠️ **若额外想声称"imagine 机制 > re-observe 机制"（因果比较）**，两者必须**架构对齐**——把 editor 移植进同一 FastWAMJoint backbone，同一份权重跑两种模式，否则差值里混着架构差异。若只做 Pareto 支配（vs reactive），此对齐非必需。**先决定要不要这条因果 claim。**
- **C2 消融**：对称专家 vs 小 action 专家，在**固定下游成功率**下比 latency/显存；扫 `joint_attn_every_k ∈ {0,1,2,4,8}` 对照 AsyMoT 表看世界模型场景拐点；与 action 专家深度**联合搜索**。

### 9.4 下游任务
在 RoboTwin（[third_party/RoboTwin](third_party/RoboTwin)）等评测比较成功率。**任务集应覆盖强预判需求场景**（动态避障、多步序列、遮挡后重现）——reactive 在这些任务上最吃亏，最能放大想象的收益；若全用当前观测已足够的任务，对照会打平、结论 inconclusive。

---

## 10. Related Work 定位

**关键**：新颖性锚在"**便宜的显式想象**"，不是"想象有价值"（后者有几十年 model-based RL 前科）。

| 相关工作 | 它是什么 | 本工作如何切割 |
|---|---|---|
| **Dreamer 系（latent imagination）** | 在 latent 空间想象、规划 | 我们在**显式像素级视频世界模型**里想象，且**廉价可在线部署** |
| **UniPi / video-as-policy** | 生成完整视频再执行，open-loop、昂贵 | 我们是**少步 rollout + 冻结 KV** 的在线廉价版本 |
| **FastWAM / AHA-WAM lineage** | 砍想象（reactive）/ 重观测（editor） | 同源里**第一个保留想象却不牺牲速度**——最本地化的 novelty 锚点 |
| **AsyMoT (TwinBrainVLA, `\cite{TwinBrainVLA}`)** | "非对称"=注意力方向 + 梯度流非对称，**两塔同构** | 我们的异构 = **专家尺寸**非对称（正交）；命名用 heterogeneous / size-asymmetric 拉开撞名 |

**AsyMoT interaction-frequency 消融**（C2 方案 a 的经验背书）：joint attention 按间隔 `k` 稀疏化——

| Interval $k$ | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 58.4 | **59.4** | 57.4 | 56.5 | 55.9 |
| Qwen3-VL-4B | 64.5 | 64.1 | **66.7** | 62.5 | 61.9 |

隔 1~2 层反而更好——跨专家 attention 可大幅稀疏。

**必须主动划清的 prior art（同源最致命）**：history 记忆、chunk 动作、异步 offset、proprio、闭环重观测 editor、蒸馏加速——**已被 AHA-WAM 占据，一律不当创新，仅作工程组件复用**。

---

## 11. 关键技术风险

1. **训练-推理掩码失配（最高）**：必须用 FastWAMJoint 掩码训练的 checkpoint；M0 先核对现有权重训练时的掩码模式。
2. **冻结 video KV 的想象是否够准**：K_v 太小则未来帧仍接近噪声；扫 K_v ∈ {1,2,3,4} 看拐点。
3. **prefill timestep 对齐**：video KV 的 `t_mod` 必须与阶段 A 末态噪声等级一致。
4. **stale cache 误差**：video KV 在动作循环中冻结。若动作对 video 实时性敏感，可退化为"每 N 个 action 步刷新一次 video KV"（成本介于本方案与 FastWAMJoint 之间）。
5. **C1/C2 读成拼贴**：叙事必须写清 [§5](#5-c1--c2为什么它们必须在同一篇论文里) 的因果胶水，否则 reviewer 视作两个无关 trick。
6. **想象语义被误读**：[§6](#6-想象的语义action-agnostic-未来先验决定性声明) 必须主动声明是 action-agnostic 先验。

---

## 12. Limitations & Future Work

- **想象是 action-agnostic 的（本文的明确边界）**：被想象的未来不被最终动作条件化。**方案 B（action-conditioned 想象）作为 future work**：video rollout 吃一个粗动作估计（coarse action → 条件化 rollout video → 精修 action），更接近 MPC，但多一个循环、更贵，会侵蚀"快"——需评估是否值得。
- **方案 b（head_dim 解耦）** 未做：作为"能否更省"的后续方向。
- **stale KV 的刷新策略**：周期性刷新 video KV 的 latency-quality 权衡未充分探索。

---

## 13. 里程碑

- [ ] **M0**：核对现有 checkpoint 的训练掩码模式（决定是否重训/微调）。
- [ ] **M1**：扩展 `prefill_video_cache` 支持全序列 + 自定义 timestep；单测对齐"全量联合去噪"vs"prefill+cache"在同一 video 末态下的动作输出。
- [ ] **M2**：实现 `FastWAMJoint.infer_action_fast`（C1），解耦 K_v / K_a。
- [ ] **M3（C1 小规模预实验，最高优先）**：K_v ∈ {0,1,2,3,4} 下的下游成功率 vs latency，**先确认本方案能在接近 reactive 成本下逼近上界**——若不能，及早止损或回到训练侧。
- [ ] **M4**：实现 C2（放开 num_layers + `joint_attn_every_k`），联合搜索"交互层数 × action 专家深度"，画 C1 vs C1+C2 的 Pareto 左移。
- [ ] **M5**：（可选）移植 AHA-WAM editor 进同 backbone，做 imagine-vs-re-observe 架构对齐的因果比较。
- [ ] **M6**：RoboTwin 强预判任务集上的完整 Pareto 主图 + 消融。

---

## 附：可复用清单

| 来源组件 | 位置 | 对应 |
|---|---|---|
| DiT4DiT `sample_time` Beta(1.5,1.0) | [ActionDiT.py:256-262](../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py#L256-L262) | 训练增强（§7） |
| DiT4DiT `repeated_diffusion_steps` | [DiT4DiT.py:153-168](../DiT4DiT/DiT4DiT/model/framework/DiT4DiT.py#L153-L168) | 训练吞吐（§7） |
| DiT4DiT 小 action 头 DiT-B/L | [ActionDiT.py:211-214](../DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py#L211-L214) | C2 佐证 |
| AHA-WAM editor（zero-init 门控残差 delta） | [../AHA-WAM/.../mot.py:15-144](../AHA-WAM/src/ahawam/models/wan22/mot.py#L15-L144) | re-observe 对照 / M5 |
| AsyMoT interaction-frequency 消融 | `\cite{TwinBrainVLA}` | C2 方案 a 背书 |
