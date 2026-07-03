# Imagine-Fast WAM — 代码实现计划

## Context

论文主线是 **latency–quality Pareto**："保留想象却不牺牲速度的 World-Action Model"（详见 [plan_imagine_fast_wam.md](../../Projects/FastWAM/plan_imagine_fast_wam.md)）。两个贡献：

- **C1（imagine-fast 推理）**：`K_v` 次 video 前向 + 1 次全量 video prefill + `K_a` 次 action-only 前向；`K_v ≪ K_a` → 砍掉大部分 video 侧 FLOPs。
- **C2（异构 MoT）**：跨专家 joint attention 按 interaction schedule 稀疏化（含"action 专家更浅"），压低 action loop 的成本。

**现状（决定计划形态）**：无任何 FastWAM checkpoint，从预训练 backbone（Wan2.2 5B video + ActionDiT）**从头联合训练**。因此训练与推理掩码/结构**由第一天就一致**，无需 M0 checkpoint 核对。

**两条关键代码事实**（探索确认）：
1. `mot.prefill_video_cache` / `forward_action_with_video_cache`（[mot.py:257-445](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）**已支持任意 video 序列长度、任意 timestep、全量 `[Sv+Sa]` joint 掩码**；`FastWAMJoint._build_mot_attention_mask`（[fastwam_joint.py:28-49](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam_joint.py)）已产出全量 action→video 掩码。→ **C1 主要是新增编排方法，不是深水改造。**
2. `FastWAMJoint` 里 **video 完全独立于 action**（`video→action` 掩码恒 False + `action_conditioned=False`）。→ phase A 就是**独立视频生成**；且"双向 mixed attention"说法需在论文里更正为 action←video 单向条件化。

---

## 设计核心：统一的 Interaction Schedule（C2 的抽象）

因为 video 从不 attend action，唯一跨专家耦合是 **action→video**。把它抽象成一张 schedule：action 的第 `j` 层要么 (a) 只做 action-only self-attn，要么 (b) joint-attend 指定 video 层的 KV。

- 表示：`interaction_schedule` = 一组 `(video_layer_idx, action_layer_idx)` 的 joint 点；由 `(num_video_layers, num_action_layers, joint_attn_every_k)` 生成，也可显式传入。
- **degenerate case**：`num_video_layers == num_action_layers` 且 `every_k=1` → 每层 joint → 必须**逐比特复现当前 `mot.forward`**（回归锚点）。
- **稀疏 case**：`every_k>1`，等深 → #6。
- **异构深度 case**：`num_action_layers < num_video_layers`，action 各层映射到部分 video 层 → 方案 a。

三条代码路径必须**一致**地消费这张 schedule（否则训练-推理失配）：
- 训练前向 `MoT.forward`（[mot.py:472-556](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）
- 推理 prefill `prefill_video_cache`（[mot.py:257-341](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）
- 推理 action loop `forward_action_with_video_cache`（[mot.py:343-445](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）

---

## 实现阶段

### 阶段 0 — 放开对称约束（C2 前置，低风险）
- 删/放宽 `num_layers` assert：[mot.py:39-42](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py) 与 [fastwam.py:188-189](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam.py)。
- **保留** `num_heads` / `attn_head_dim` assert（[mot.py:43-51](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)、[fastwam.py:184-187](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam.py)）——共享 `flash_attention` 沿 seq 维 concat，head 维必须一致（这正是我们走方案 a 不走 b 的原因）。

### 阶段 1 — MoT interaction schedule（C2 核心，train 侧）
- `MoT.__init__`（[mot.py:15-56](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）新增参数：`joint_attn_every_k`（或显式 `interaction_schedule`）。用 `self.expert_order`/各 expert `len(blocks)` 计算 schedule。
- 重构 `MoT.forward` 的层循环（[mot.py:472-554](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）：
  - video 塔照常跑全部 `L_v` 层 video-only self-attn（video 独立，逻辑不变）。
  - action 塔跑 `L_a` 层：非 joint 层用 action-only 掩码（`mask[Sv:,Sv:]` 那块）做 self-attn；joint 层才 concat 对应 video 层 KV 做 mixed attention（复用现有 `_mixed_attention` [mot.py:77-97](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）。
- **验证锚点**：等深 + `every_k=1` 时，输出必须与重构前的 `mot.forward` 数值一致（见 tests）。

### 阶段 2 — C1 推理方法 `FastWAMJoint.infer_action_fast`
新增于 [fastwam_joint.py](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam_joint.py)，编排三阶段（参数 `num_video_steps=K_v`、`num_action_steps=K_a` 解耦）：
- **Phase A（K_v 步 video rollout）**：采样全长 `latents_video`，用 `infer_video_scheduler` 跑 `K_v` 步；每步推进 video 并重置首帧 `latents_video[:,:,0:1]=first_frame_latents`（对齐 [fastwam.py:934](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam.py) 的重置逻辑）。首版复用 `_predict_joint_noise`（[fastwam.py:614-676](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam.py)）取其 video 输出（action 输出丢弃）；**优化项**：因 video 独立于 action，可换成 video-only 前向省掉 action 分支。
- **Phase B（1 次全量 prefill）**：`self.mot.prefill_video_cache(...)`，传入 phase A 末态**完整** video 序列 + `attention_mask[:Sv,:Sv]`（`Sv`=全序列）。**关键**：`video_t_mod` 必须用 phase A **末步的 timestep**（非 0），经 `video_expert.pre_dit` 对齐（探索确认 prefill 已支持任意 t_mod）。
- **Phase C（K_a 步 action-only）**：复用现有 action loop：`_predict_action_noise_with_cache`（[fastwam.py:738-767](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam.py)）→ `forward_action_with_video_cache`，传全量 `FastWAMJoint` 掩码、`video_seq_len`=全序列。**该路径已按 interaction schedule 改造后自动稀疏**（阶段 3）。
- `K_v=0` 退化为 reactive（仅首帧），是 base `infer_action` 的特例——保留作对照。

### 阶段 3 — 推理侧 cache 路径消费 schedule（C1×C2 接合）
- `prefill_video_cache`：仍缓存 video 全层 KV（video 独立，无需改交互逻辑；可选只缓存 schedule 引用到的 video 层以省显存）。
- `forward_action_with_video_cache`（[mot.py:392-444](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)）：按 schedule，非 joint 的 action 层跳过 `k_video/v_video` concat（[mot.py:426-427](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)），只做 action self-attn；joint 层取**对应 video 层**的 cache。**这是 phase C 成本的最大杠杆**（省掉对 `Sv` 个 video key 的 attention）。
- 去掉/放宽 cache 长度必须 == `num_layers` 的校验（[mot.py:371-374](../../Projects/FastWAM/src/fastwam/models/wan22/mot.py)），改为按 schedule 校验。

### 阶段 4 — 配置与 backbone
- `configs/model/fastwam_joint.yaml`：`action_dit_config.num_layers` 可 < video（如 12 vs 30）；新增 `mot` 侧 `joint_attn_every_k`。
- **异构深度需重生 action backbone `.pt`**：`scripts/preprocess_action_dit_backbone.py` 生成对应层数的 `ActionDiT_*_Nlayer.pt`（action_dit.py:170-220 是 strict shape/meta 校验，否则报错）。等深稀疏则无需重生。
- 训练脚本沿用 [scripts/train_zero2.sh](../../Projects/FastWAM/scripts/train_zero2.sh) → `scripts/train.py` → `create_fastwam_joint`，仅改 model config。

---

## 关键风险与对策
1. **训练-推理 schedule 失配**：三条路径共用同一份 schedule 生成函数（单一真源），tests 覆盖一致性。
2. **prefill timestep 对齐**：phase B 的 `video_t_mod` = phase A 末步 timestep，单测比对。
3. **重构回归**：等深 `every_k=1` 必须复现旧 `mot.forward`（数值 allclose）。
4. **异构深度语义**：action↔video 层映射需明确写死并注释；先在等深验证机制，再开异构。

---

## 验证

**单元测试**（`tests/` 目前无 tiny-model 用例，需新建；用 `from_wan22_pretrained(..., skip_dit_load_from_pretrain=True)` + 小 config 构造微型模型）：
- `test_mot_schedule_dense_equiv`：等深 + `every_k=1`，`MoT.forward` 数值等于重构前基线。
- `test_infer_action_fast_upper_bound`：固定 seed，`infer_action_fast(K_v 大, K_a 大)` ≈ `FastWAMJoint.infer_action`（oracle 上界），`allclose(atol=1e-2)`（对齐现有 [fastwam.py:936-942](../../Projects/FastWAM/src/fastwam/models/wan22/fastwam.py) 的 cross-check 容差）。
- `test_prefill_timestep_alignment`：phase B 用末步 timestep 时，cache 出的动作与全量 joint 去噪一致。
- `test_sparse_action_cache`：`forward_action_with_video_cache` 在稀疏 schedule 下不 concat 非 joint 层的 video KV，且形状/掩码正确。

**端到端**：
- 训练一版 FastWAMJoint-from-scratch（等深 dense 先跑通，再切稀疏/异构深度）。
- K_v ∈ {0,1,2,3,4} 消融：动作精度 vs latency/显存，画 Pareto 主图（reactive / oracle / imagine-fast / +C2）。
- RoboTwin（[third_party/RoboTwin](../../Projects/FastWAM/third_party/RoboTwin)）强预判任务上的成功率。

---

## 建议实现顺序
阶段 0 → 阶段 1（+ dense 等价测试）→ 阶段 2+3（infer_action_fast + 稀疏 cache，+ 上界测试）→ 阶段 4（等深 dense 训练跑通）→ 切稀疏 → 切异构深度（重生 backbone）→ 消融 + Pareto。