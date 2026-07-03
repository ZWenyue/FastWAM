# 代码修改报告 — Imagine-Fast WAM (C1 + C2)

> 目标：让 FastWAM 成为"**保留想象却不牺牲速度**"的 World-Action Model。
> - **C1（imagine-fast 推理）**：`K_v` 次 video 前向 + 1 次全量 video prefill + `K_a` 次 action-only 前向。
> - **C2（异构 MoT）**：跨专家 joint attention 按 interaction schedule 稀疏化（含 action 专家更浅）。
>
> 关联文档：主线 [plan_imagine_fast_wam.md](./plan_imagine_fast_wam.md)、实现计划 `optimized-snuggling-diffie.md`。

---

## 0. 一句话总览

| 文件 | 改了什么 | 属于 |
|---|---|---|
| [src/fastwam/models/wan22/mot.py](src/fastwam/models/wan22/mot.py) | 放开等深约束；引入 interaction schedule；`forward` 重构为 video 栈→action 栈；prefill / action-cache 复用同一套 helper | C2 + 一致性 |
| [src/fastwam/models/wan22/fastwam.py](src/fastwam/models/wan22/fastwam.py) | 删 `num_layers` assert（保留 head 维）；`from_wan22_pretrained` 新增 `joint_attn_every_k` | C2 |
| [src/fastwam/models/wan22/fastwam_joint.py](src/fastwam/models/wan22/fastwam_joint.py) | 新增 `infer_action_fast`（phase A/B/C 编排） | C1 |
| [src/fastwam/runtime.py](src/fastwam/runtime.py) | `create_fastwam_joint` 新增 `joint_attn_every_k` 并透传 | C2 配置贯通 |
| [configs/model/fastwam_joint.yaml](configs/model/fastwam_joint.yaml) | 新增 `joint_attn_every_k` 配置项 + 异构深度说明 | C2 配置 |
| [tests/test_mot_interaction_schedule.py](tests/test_mot_interaction_schedule.py) | 新增单测（等价性、一致性、异构深度、约束） | 验证 |

**关键设计洞察**：`FastWAMJoint` 里 video 塔**完全独立于 action 塔**（`video→action` 掩码恒 False + `action_conditioned=False`）。因此唯一的跨专家耦合是 `action→video`，可抽象成一张 schedule；训练前向也能拆成"video 独立跑完 → action 按 schedule 读 video KV"，与推理的 prefill+cache 天然同构。

---

## 1. mot.py（核心）

### 1.1 `MoT.__init__` — 放开等深、引入 schedule
- **删除**：所有专家 `num_layers` 必须相等的 assert。
- **保留**：`num_heads` / `attn_head_dim` 必须相等的 assert（共享 `flash_attention` 沿 seq 维 concat Q/K/V 的硬约束——这是为何走"方案 a：只放开深度"而非"方案 b：head_dim 解耦"）。
- **新增字段**：`num_video_layers`、`num_action_layers`（`num_layers` 保留 = video 深度，向后兼容）。
- **新增参数**：
  - `joint_attn_every_k: int = 1` —— 生成 schedule。
  - `interaction_schedule: Optional[list[Optional[int]]] = None` —— 显式覆盖。
- **新增约束**：目前只支持 `{"video","action"}` 两专家（其余抛 `NotImplementedError`）。

### 1.2 `MoT.build_interaction_schedule`（新 staticmethod）
把 `(num_video_layers, num_action_layers, joint_attn_every_k)` 映射成长度 = action 深度的列表，每项是"该 action 层要 joint-attend 的 video 层号"或 `None`（solo）：
- action 层 `ai` 为 joint 当且仅当 `ai % k == 0`（`ai=0` 恒 joint → action 至少看一次 video）。
- 等深：joint 层映射到同号 video 层（`vi = ai`）。
- 异构深度：joint 层按比例映射到 video 深度（`round(ai*(Lv-1)/(La-1))`）。

示例：`f(4,4,1)=[0,1,2,3]`（dense）；`f(6,6,2)=[0,None,2,None,4,None]`（稀疏）；`f(6,3,1)=[0,2,5]`（异构）。

### 1.3 两个共享 helper（新增）
- `_run_video_stack(...)`：video 专家独立跑完所有层（video-only self-attn），返回 `(最终 video tokens, 逐层 K/V 缓存)`；`cache_layers` 只缓存 schedule 引用到的 video 层以省训练显存。
- `_run_action_stack(...)`：action 专家逐层跑；solo 层用 `[Sa,Sa]` 掩码只做 action self-attn，joint 层 concat `[对应 video 层 KV, action]` 用 `[Sa,Sv+Sa]` 掩码做 mixed attention。

### 1.4 三个入口改为复用 helper
- `forward`（训练）：切成 `_run_video_stack` → `_run_action_stack`；从传入的 joint 掩码切出 `video_self / action_self / action_joint` 三块子掩码。**dense（k=1、等深）时与原 joint-concat 前向数值等价**（已单测）。
- `prefill_video_cache`（推理）：内部改调 `_run_video_stack`，返回 list（长度 = video 深度）。签名与返回类型不变。
- `forward_action_with_video_cache`（推理）：内部改调 `_run_action_stack`，按 schedule 决定 joint/solo；缓存长度校验从 `== num_layers` 改为 `== num_video_layers`。

> **成本收益**：即使 dense，新结构也不再计算被掩码的 `video→action` 区域，略省于旧 joint。稀疏 / 异构深度时，action 层跳过对 `Sv` 个 video key 的 attention —— 这是 phase C（K_a 步）成本的最大杠杆。

---

## 2. fastwam.py

- **删除** `from_wan22_pretrained` 里 "ActionDiT num_layers 必须等于 video" 的 assert；**保留** num_heads / attn_head_dim 的 assert。
- **新增参数** `joint_attn_every_k: int = 1`，透传给 `MoT(...)`。默认 1 → dense → 现有 base FastWAM 行为不变。

---

## 3. fastwam_joint.py — `infer_action_fast`（C1 新方法）

三阶段编排，`num_video_steps`(K_v) 与 `num_action_steps`(K_a) **解耦**：

- **Phase A**：全长 `latents_video` 从噪声出发跑 `K_v` 步去噪（每步重置首帧），得到 action-agnostic 的"想象未来"。（当前复用 `_predict_joint_noise` 取其 video 输出；因 video 独立于 action，改 video-only 前向是后续优化。）
- **Phase B**：对末态完整 video 序列在 `timestep=0`（近干净）做一次 `pre_dit` + `prefill_video_cache`，得到全序列 video KV。
- **Phase C**：`K_a` 步 action-only 去噪，复用冻结的 video KV，走已支持 schedule 的 `_predict_action_noise_with_cache` → `forward_action_with_video_cache`。

`K_v=0` 退化为 reactive（仅首帧），对应 base `FastWAM.infer_action`。

---

## 4. runtime.py + config

- `create_fastwam_joint` 新增 `joint_attn_every_k: int = 1` 并透传给 `FastWAMJoint.from_wan22_pretrained`（base FastWAM / IDM 工厂不传 → 默认 1，行为不变）。
- `configs/model/fastwam_joint.yaml` 新增 `joint_attn_every_k: 1`，并注释：异构深度需把 `action_dit_config.num_layers` 设小于 video **并重生 action backbone `.pt`**（`scripts/preprocess_action_dit_backbone.py`，因 `action_dit.py` 是 strict shape/meta 加载）。

---

## 5. 测试（tests/test_mot_interaction_schedule.py，5 项全过）

用微型 fake experts（实现 MoT 用到的 block 接口）在 CPU 上运行，无需预训练权重：

| 测试 | 验证内容 |
|---|---|
| `test_schedule_builder` | schedule 生成逻辑正确 |
| `test_dense_equivalence_to_joint_concat` | **k=1+等深 数值复现原 joint-concat forward**（回归锚点） |
| `test_train_forward_matches_inference_cache_path` | `forward` 的 action 输出 == `prefill`+`forward_action_with_video_cache`，覆盖 dense / 稀疏(k=2) / **异构深度(6v-3a)** —— C1 依赖的训练-推理一致性 |
| `test_heterogeneous_depth_runs_and_shapes` | 异构深度可跑、输出形状正确 |
| `test_head_dim_mismatch_rejected` | head 维不一致被正确拒绝 |

运行（此 env 无 pytest，可直接跑）：
```bash
cd /home/l/Projects/FastWAM
python -c "import tests.test_mot_interaction_schedule as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]; print('ok')"
```

---

## 6. 向后兼容性

- 所有新参数默认值都还原旧行为：`joint_attn_every_k=1` + 等深 = 原 dense MoT。
- `prefill_video_cache` / `forward_action_with_video_cache` / `forward` 的**公共签名不变**。
- base `FastWAM`、`FastWAMIDM` 路径不受影响（IDM 继承 `FastWAMJoint`，仍用 `{video,action}` 两专家）。
- ⚠️ **改变参数形状的场景**：异构深度会改变 action 专家参数量，无法从旧 checkpoint resume，且需重生 action backbone `.pt`。等深稀疏（仅 `joint_attn_every_k`）**不改参数形状**，可直接从头训 / finetune。

---

## 7. 尚未做 / 需在真实模型（H200）上验证

- **e2e 正确性锚点**（对应实现计划 M1）：对同一 frozen video 状态、同一 timestep，一步 `_predict_action_noise_with_cache` 应 == 一步 `_predict_joint_noise` 的 action 输出。MoT 级已验证等价，FastWAM 级需真实 `pre_dit`/VAE，本地环境建不起。
- **注意**："`infer_action_fast(K_v 大) ≈ FastWAMJoint.infer_action`"**不成立**（oracle 让 video 随 action 共同演化，fast 冻结 video，条件轨迹不同）。真正的 oracle 恢复条件是"每个 action 步刷新 video KV"，非单纯加大 K_v。
- video-only phase A 前向（省掉 rollout 中无用的 action 分支）。
- 异构深度的 action backbone `.pt` 重生（训练时步骤）。
