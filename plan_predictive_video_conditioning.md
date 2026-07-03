# 方案：Imagine-the-Future —— world model 想象未来对动作的价值（原方案2，已重定位）

> **定位（2026-06 更新）**：不再把本方案卖作"推理加速"，而是卖作一个**科学对照实验**——
> 在 FastWAM/AHA-WAM 这条 lineage 里，验证 **"想象未来"(imagine-the-future)** 能否带来
> **"重观测现在"(re-observe-the-present)** 给不了的 zero-shot 收益。
> 做法仍借鉴 DiT4DiT 的"视频塔产出一次预测性特征、动作头消费该特征"，并保留 FastWAM 双向 MoT 的表达力。

---

## 0. 重要更新：AHA-WAM（同源后继）如何改变本方案定位

**AHA-WAM 是 FastWAM 的同源后继**（同一套 `wan22` 模块 / 同一个 `MoT` / 同一个 `prefill_video_cache`，且仓库内直接带 `fastwam.py` 与 `distill/fastwam_*`）。它对本方案有三点决定性影响：

1. **AHA-WAM 推理时照样不 rollout 视频。** 见 [`AHA-WAM/.../ahawam.py:435-454,1157`](../../AHA-WAM/src/ahawam/models/wan22/ahawam.py#L435-L454)：`timestep_video=0`、只编码干净首帧。它走的是**另一条效率路线**——加 `LayerwiseChunkKVCacheEditor`（每 chunk 用新观测对首帧 video KV 生成门控 delta，[`mot.py:15-144`](../../AHA-WAM/src/ahawam/models/wan22/mot.py#L15-L144)）+ history KV（滚动记忆），**唯独回避了未来想象**。
2. **这反而坐实了本方案的诊断**："整个 lineage 都把 world model 的 imagination 丢了"——FastWAM 直接丢，AHA-WAM 用"重观测 + 记忆"绕开，没人真正用"想象未来"。
3. **风险与对策**：reviewer 会问"既然能 re-observe（editor），为什么要花成本 imagine future？" → **必须把 AHA-WAM 的 editor 当对照组**，用实验证明 imagine-the-future > re-observe-the-present。这样 AHA-WAM 从"威胁"变成本方案**最强的对照 baseline**。

> 结论：本方案的工程新意（KV-cache 提速）被 AHA-WAM 的蒸馏栈削弱，但**科学问题（imagine vs re-observe）反而因 AHA-WAM 的存在而更清晰、更有对照价值**。

---

## 1. 问题背景

FastWAM 当前把 world model 的预测信号**丢了两次**：

1. **`infer_action` 根本不 rollout 视频。**
   见 [`fastwam.py:998-1022`](../src/fastwam/models/wan22/fastwam.py)：`video_pre` 的输入 `x=first_frame_latents` 只有一帧、`timestep_video=0`（干净），`prefill_video_cache` 缓存这一帧的 KV，动作循环全程只读首帧。未来视频从未生成，动作退化为"首帧 + 指令"的反应式策略。

2. **`infer_joint` 即使 rollout 了视频，动作也被掩码挡住看不到未来帧。**
   见 `_build_mot_attention_mask`（[`fastwam.py:404-406`](../src/fastwam/models/wan22/fastwam.py)）：
   ```python
   # action -> first-frame video only
   first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
   mask[video_seq_len:, :first_frame_tokens] = True
   ```
   动作 query 只允许 attend 视频首帧 token，未来帧 token 全被屏蔽。

这也解释了 [`fastwam.py:893-898`](../src/fastwam/models/wan22/fastwam.py) 的 assert —— 它**期望** `infer_joint` 与 `infer_action` 给出相同动作。从 world model 视角看，这恰恰说明"想象未来"对动作毫无贡献。

### 根因
`infer_action` 的 KV-cache 提速成立的前提，就是动作只依赖首帧视频（未来帧没去噪，无法被 attend）。
**FastWAM 是用"砍掉对想象未来的依赖"换来了动作的廉价推理。**

---

## 2. 现有三条路径定位

| 路径 | 掩码（action→video） | 视频是否 rollout | 动作成本 | 是否用上 world model |
|---|---|---|---|---|
| `FastWAM.infer_action` | 仅首帧 | 否（只编码首帧） | 廉价（KV-cache，video prefill 一次） | ❌ 完全丢失 |
| `FastWAM.infer_joint` | 仅首帧 | 是（步数锁定） | 昂贵（每步全量 MoT） | ❌ 生成了但被掩码屏蔽 |
| `FastWAMJoint.infer_action` | **全部 video** | 是（步数锁定全量联合去噪，[`fastwam_joint.py:210-232`](../src/fastwam/models/wan22/fastwam_joint.py)） | 昂贵（无 KV-cache 复用） | ✅ 正确但慢 |
| **`AHA-WAM` editor 路径**（对照组） | 首帧 + 每 chunk 门控 delta 编辑 | 否（不 rollout，靠新观测**编辑**首帧 KV） | 廉价（editor 小网络 + history KV） | △ **重观测现在，不想象未来** |

> 新增的 AHA-WAM 行是本方案的**直接对照组**：它和方案2 都"廉价"，区别只在 **imagine-the-future（方案2）vs re-observe-the-present（editor）**。下游指标的差值，就是"想象未来"的净价值。

**方案2 要填的空位：** 拿到 `FastWAMJoint` 的正确条件（action attend 全部 video），同时把 `FastWAM` 的 KV-cache 提速接回来——即
**Joint 掩码 + 少步 video rollout + 一次性全量 video KV 缓存 + action 多步廉价去噪。**

---

## 3. 方案2 核心思想

借鉴 DiT4DiT：视频塔不需要被充分去噪到高质量画面，动作需要的是**"对未来的预测性特征"**。
DiT4DiT 让 video DiT 跑一次前向（`capture_step_index=0`）就在 hidden 里编码未来预测，动作头 cross-attend 该 hidden。

FastWAM 的对应改造（保留双向 MoT，不退回单向 cross-attn）：

```
阶段 A：视频少步 rollout（K_v 步，K_v 远小于动作步数）
        latents_video 从纯噪声出发，跑 K_v 步联合/独立去噪，
        得到一个"对未来有预测性"的 video latent 序列（含未来帧，非纯噪声）。

阶段 B：一次性 prefill 全量 video KV
        对阶段 A 末态的完整 video 序列（首帧 + 未来帧）做一次 MoT video 前向，
        缓存每层 K/V（扩展现有 prefill_video_cache，使其缓存全序列而非仅首帧）。

阶段 C：动作多步廉价去噪（K_a 步）
        action 循环复用阶段 B 的冻结全量 video KV，
        attend 全部 video token（Joint 掩码），只重算 action 自身的 Q/K/V。
```

成本对比（设 video 序列长 Sv、动作步数 K_a、视频步数 K_v）：
- `FastWAMJoint.infer_action`：K_a 次全量 MoT 前向（video+action 每步都重算）。
- **方案2**：K_v 次全量 video 前向 + 1 次全量 video prefill + K_a 次 action-only 前向。
  当 K_v << K_a 且 action 序列远短于 video 序列时，省下大部分 video 侧 FLOPs。

> 与 DiT4DiT 的差异：DiT4DiT 的 video 是 detach 冻结的单向条件；
> 方案2 的 video KV 来自联合训练的 MoT，保留双向梯度互通带来的 world model 质量。

---

## 4. 训练侧前提（决定性）

**方案2 的推理（action attend 全部 video）要求模型在训练时就学过 action→全量 video 注意力。**

- 基座 `FastWAM` 训练用首帧-only 掩码 —— 用它的 checkpoint 跑方案2 会注意力分布失配，**不可直接用**。
- `FastWAMJoint` 重写了 `_build_mot_attention_mask`（[`fastwam_joint.py:29-49`](../src/fastwam/models/wan22/fastwam_joint.py)），其 `training_loss` 继承自基座并调用 `self._build_mot_attention_mask`，因此 **FastWAMJoint 训练时 action 已经 attend 全部（带噪）video**。

> 结论：**方案2 应基于 FastWAMJoint 训练的 checkpoint**。若现有权重是基座 FastWAM 训练的，需要先用 Joint 掩码继续训练 / 微调。

训练时 video timestep 随机采样（[`fastwam.py:459`](../src/fastwam/models/wan22/fastwam.py)），动作见过各噪声等级的 video；
推理时少步 rollout 的 video 处于一组递减噪声等级，落在训练分布内，无需额外训练改动即可对齐。

**可选增强（参考 DiT4DiT，后续迭代）：**
- 给 video 加显式未来预测损失塑造首步 hidden 的预测性（FastWAM 的 `loss_video` 本身已是视频 FM 目标，已具备此性质，优先级低）。
- high-sigma 采样：强制一小部分样本落到极高噪声，强化少步 rollout 首步所处的高噪声区表现。

---

## 5. 推理侧改造细节

新增方法（建议放在 `FastWAMJoint`，命名如 `infer_action_fast` / `infer_joint_fast`）：

### 5.1 阶段 A — 视频少步 rollout
- 复用 `infer_video_scheduler.build_inference_schedule(num_inference_steps=K_v)`。
- 循环内调用 `_predict_joint_noise`（或仅 video 分支前向）推进 `latents_video`，每步重置首帧 `latents_video[:, :, 0:1] = first_frame_latents`。
- 末态 `latents_video` 即"预测性 video 特征载体"。
- 关键参数：`num_video_steps`（K_v，建议 2~4）与 `num_action_steps`（K_a，建议 ≥ 现有 20）**解耦**。

### 5.2 阶段 B — 全量 video KV prefill（需扩展现有实现）
- 现有 `prefill_video_cache`（[`mot.py:257-341`](../src/fastwam/models/wan22/mot.py)）已能对任意 video 序列做逐层 K/V 缓存，输入 `video_attention_mask` 为 `[Sv, Sv]`。
- 当前 `infer_action` 传入的是**仅首帧**的 video（Sv = 单帧 token 数）。方案2 改为传入**阶段 A 的完整 video 序列**，`video_attention_mask` 用 `build_video_to_video_mask` 的全序列结果。
- 需要确定 prefill 时 video 用哪个 timestep：建议用阶段 A 末步的 `timestep_video`（而非 0），与 rollout 末态一致。这点需在 `pre_dit` 的 `t_mod` 上对齐。

### 5.3 阶段 C — 动作循环复用全量 video KV
- 复用 `forward_action_with_video_cache`（[`mot.py:343-445`](../src/fastwam/models/wan22/mot.py)）——它已支持 action 拼接 `[k_video, k_action]` 做 mixed attention，并用传入的 `attention_mask` 取 action query 行。
- **关键**：传入的 `attention_mask` 必须是 `FastWAMJoint._build_mot_attention_mask` 的全量版本（action→全部 video），而非基座的首帧-only 版本。当前 `_predict_action_noise_with_cache`（[`fastwam.py:694-723`](../src/fastwam/models/wan22/fastwam.py)）已把 `attention_mask` 透传，逻辑可直接复用，只需保证掩码来源正确。
- `video_seq_len` 改为全序列长度（而非首帧）。

### 5.4 与基座 `infer_action` 的关系
- 基座 `infer_action` 的"video timestep=0、仅首帧 prefill"可视为方案2 在 `K_v=0、Sv=首帧` 的退化特例。
- 可考虑把方案2 实现为 `infer_action` 的参数化扩展（新增 `num_video_steps`、`video_kv_scope='first_frame'|'full'`），保持向后兼容。

---

## 6. 代码改动点清单

| 文件 | 改动 | 说明 |
|---|---|---|
| `fastwam_joint.py` | 新增 `infer_action_fast`（核心） | 阶段 A/B/C 串联，解耦 K_v / K_a |
| `mot.py` `prefill_video_cache` | 支持非首帧 timestep 的全序列 prefill | 目前已能处理全序列长度，需确认 `video_t_mod` 用 rollout 末步 timestep |
| `fastwam.py` `_predict_action_noise_with_cache` | 确认全量掩码透传 / 参数化 | 复用，注意 `video_seq_len`、`attention_mask` 来源 |
| `fastwam.py` `_build_mot_attention_mask` | 不改基座；方案2 走 Joint 版本 | 训练/推理掩码必须一致 |
| 配置 | 新增 `num_video_steps`、`num_action_steps` 推理参数 | 解耦步数 |

> 注意 [`fastwam_idm.py`](../src/fastwam/models/wan22/fastwam_idm.py) 是另一变体（IDM，逆动力学），不在本方案范围，但其掩码构造可作参考。

---

## 7. 关键技术风险

1. **训练-推理掩码失配（最高风险）**：必须用 FastWAMJoint 掩码训练的 checkpoint。先核对当前权重训练时的掩码模式。
2. **冻结 video KV 的"想象"是否够准**：K_v 太小则未来帧仍接近噪声，预测性不足；需扫 K_v ∈ {1,2,3,4} 看动作精度拐点。
3. **prefill timestep 对齐**：video KV 用的 `t_mod` 必须与阶段 A 末态噪声等级一致，否则 K/V 分布偏移。
4. **stale cache 误差**：方案2 video KV 在动作循环中冻结不更新。若动作精度对 video 实时性敏感，可退化为"每 N 个 action 步刷新一次 video KV"（成本介于方案2 与 FastWAMJoint 之间）。
5. **首帧重置一致性**：阶段 A 每步重置首帧 latent，prefill 时也需用同一首帧。

---

## 8. 验证计划

1. **正确性对齐**：固定 seed，方案2（K_v 取大、K_a 取大、刷新频繁）应逼近 `FastWAMJoint.infer_action` 的动作输出，作为上界基准。
2. **消融 K_v**：扫 K_v ∈ {0,1,2,3,4}（K_v=0 即基座首帧-only），观察动作精度 vs 推理延迟，定位性价比拐点。
3. **速度基准**：测各路径在相同 K_a 下的端到端延迟与显存：基座 `infer_action`（下界质量）、`FastWAMJoint.infer_action`（上界质量/成本）、方案2、**AHA-WAM editor 路径**。
4. **下游任务指标**：在 RoboTwin（`third_party/RoboTwin`）等评测上比较成功率，验证 world model 信号是否真带来 zero-shot 收益。

### 8.1 核心对照实验：imagine-the-future vs re-observe-the-present（论文主图）

这是本方案重定位后的**主实验**，目标是把"想象未来"的净价值单独量化出来：

| 对照组 | 条件来源 | 一句话 |
|---|---|---|
| A. 反应式（下界） | 仅首帧（基座 `infer_action`） | 既不想象也不重观测 |
| B. **re-observe**（AHA-WAM editor） | 首帧 + 每 chunk 门控 delta 重观测 | 只看"现在"的新观测 |
| C. **imagine**（方案2） | 首帧 + 少步 video rollout 的未来帧 KV | 只看"想象的未来" |
| D. imagine + re-observe（上界） | C + 每 chunk editor 重观测 | 想象未来叠加重观测 |

- **关键比较 C vs B**：若 C 在长程 / 需预判任务（避障、抓取时序、推门）上显著优于 B，则"想象未来"具有 editor 给不了的价值 → 本方案成立为科学贡献。
- **关键比较 D vs B**：若 D > B 且 D > C，说明 imagine 与 re-observe 互补，可推"二者应结合"的结论（最强叙事）。
- **若 C ≈ B**：诚实承认 reactive+re-observe 已足够，本方案降级为负结果/讨论；及早做这个实验以止损。
- 任务集建议覆盖**强预判需求**场景（动态避障、多步序列、遮挡后重现），反应式策略在这些任务上最吃亏，最能放大 imagine 的收益。

### 8.2 想象粒度连续谱（论文核心图："想象未来需要多显式？"）

方案2 的 K_v 消融天然把现有几条路径接成一条**连续谱**——从"完全不想象"到"隐式单步想象"到"多步显式 rollout"。这本身就是一张有故事性的主图。

| 粒度 | 代表方法 | 未来信息来源 | video 成本 |
|---|---|---|---|
| 不想象 | FastWAM base `infer_action` | 仅干净首帧 | 0 次未来前向 |
| **隐式想象（K_v=1，高噪声单步）** | **DiT4DiT 式 step-0 hidden** | 单次高噪声前向在未来 slot 上产出的预测性表征 | 1 次前向 |
| 少步显式想象（K_v=2~4） | 方案2 主体 | 少步 rollout 的（递减噪声）未来帧 KV | K_v 次前向 |
| 多步全 rollout（K_v 大） | `FastWAMJoint.infer_action` | 充分去噪的未来帧 | K_v 次（昂贵，上界） |
| 重观测现在（正交轴） | AHA-WAM editor | 每 chunk 新观测编辑首帧 KV | editor 小网络 |

> 关键消融：扫 K_v ∈ {0(隐式),1,2,3,4,...} 看动作精度 vs 延迟，回答 **"想象未来需要多显式？"** 若 K_v=1 的隐式 hidden 已接近 K_v 大的全 rollout，则说明"廉价隐式想象"足够，这本身是有价值的结论。

#### K_v=1 即"DiT4DiT 式 step-0 hidden"——实现映射

| | DiT4DiT | FastWAM 等价改法 |
|---|---|---|
| 输入 | 干净 cond 帧 + 噪声未来帧 | 干净首帧 + **K 个噪声未来帧 slot** |
| 前向 | video DiT 跑 1 次（高 sigma），hook layer-19 hidden（detach） | video expert 跑 1 次，`clean_prefix_frames=1`、未来帧给高 timestep |
| "hidden" 载体 | 单层 detached hidden | **逐层 video KV cache**（多层、双向训练，更丰富） |
| 动作消费 | 单向 cross-attend hidden | action attend 全量 video KV（Joint 掩码） |

**与当前 `infer_action` 的两处核心差异**（也是 K_v=1 落地的最小改动）：

1. **必须扩出未来帧 slot。** 当前 `infer_action` 只喂首帧 → 没有"未来"可编码。改为 `首帧 + K 个噪声未来帧`。**这是最核心的一处改动。**
2. **prefill 改在高噪声 timestep。** 当前在 `timestep_video=0`（干净）prefill，即使有未来帧也只是回显；改为未来帧给高 timestep、首帧靠 `clean_prefix_frames=1` 保持干净，单次前向才会在未来 slot 产出"预测"。

> 能力前提已具备：video DiT 的 `seperated_timestep` + 逐 token 时间步原生支持"首帧干净 + 未来帧高噪声"在单次前向共存（[`wan_video_dit.py:557-564`](../../AHA-WAM/src/ahawam/models/wan22/wan_video_dit.py#L557-L564)）。训练侧 video timestep 本就随机采样，高噪声单步落在训练分布内，无需额外改训练。

---

## 9. 里程碑

- [ ] **M0**：核对现有 checkpoint 的训练掩码模式（决定是否需重训/微调）。
- [ ] **M1**：扩展 `prefill_video_cache` 支持全序列 + 自定义 timestep，加单测对齐"全量联合去噪"vs"prefill+cache"在同一 video 末态下的动作输出。
- [ ] **M2**：实现 `FastWAMJoint.infer_action_fast`，解耦 K_v / K_a。
- [ ] **M3**：消融 K_v + 速度/显存基准。
- [ ] **M4**：下游任务评测，确认 zero-shot 收益与提速幅度。
- [ ] **M5（新增，最高优先）**：复现 AHA-WAM editor 路径作对照组，跑 §8.1 的 A/B/C/D 四组对照。**建议把 M5 的 C-vs-B 小规模预实验提到 M1 之前做**——若 C≈B 直接止损，避免在失效方向上投入工程。

---

## 附：与 DiT4DiT 的对应关系

| DiT4DiT | 方案2 对应 |
|---|---|
| video DiT 跑 1 次前向取 hidden（`capture_step_index=0`） | 阶段 A 少步 rollout + 阶段 B 一次性 prefill |
| action 头 cross-attend 全部 video token | 阶段 C action attend 全量 video KV（Joint 掩码） |
| `future_video_loss` 塑造预测性 hidden | FastWAM 的 `loss_video`（视频 FM 目标）已具备，可选增强 |
| video detach 冻结（单向） | 保留双向 MoT，训练时梯度互通（质量更优） |
| `repeated_diffusion_steps` 摊薄 video 前向 | 可作为训练侧后续优化（本方案聚焦推理） |

