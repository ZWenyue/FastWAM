"""Tests for the heterogeneous MoT interaction schedule (C2) and the
train-forward vs inference-cache consistency that C1 relies on.

These use tiny fake experts that implement exactly the block interface
`MoT` touches, so the tests exercise the loop structure / masking (what we
changed) without needing pretrained weights or a GPU.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

try:
    import pytest
except ModuleNotFoundError:  # allow running without pytest installed
    import contextlib

    class _Raises:
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            assert et is not None and issubclass(et, self.exc), f"expected {self.exc}"
            return True

    class _PytestShim:
        @staticmethod
        def raises(exc):
            return _Raises(exc)

    pytest = _PytestShim()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastwam.models.wan22.mot import MoT  # noqa: E402


# --- Tiny fake expert implementing the interface MoT uses --------------------

class _FakeSelfAttn(nn.Module):
    def __init__(self, d_model: int, inner: int):
        super().__init__()
        self.q = nn.Linear(d_model, inner)
        self.k = nn.Linear(d_model, inner)
        self.v = nn.Linear(d_model, inner)
        self.o = nn.Linear(inner, d_model)
        self.norm_q = nn.LayerNorm(inner)
        self.norm_k = nn.LayerNorm(inner)


class _FakeBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, head_dim: int):
        super().__init__()
        inner = num_heads * head_dim
        self.num_heads = num_heads
        self.modulation = nn.Parameter(torch.randn(1, 6, d_model) * 0.1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.self_attn = _FakeSelfAttn(d_model, inner)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def gate(self, x, gate, delta):
        return x + gate * delta


class _FakeExpert(nn.Module):
    def __init__(self, num_layers: int, d_model: int, num_heads: int, head_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList([_FakeBlock(d_model, num_heads, head_dim) for _ in range(num_layers)])
        self.num_heads = num_heads
        self.attn_head_dim = head_dim
        self.use_gradient_checkpointing = False


def _identity_freqs(seq_len: int, head_dim: int) -> torch.Tensor:
    # freqs of magnitude 1 => rope_apply is the identity rotation.
    return torch.ones((seq_len, 1, head_dim // 2), dtype=torch.complex64)


def _build(num_video_layers, num_action_layers, joint_attn_every_k, d_video=16, d_action=8, num_heads=2, head_dim=4):
    torch.manual_seed(0)
    ve = _FakeExpert(num_video_layers, d_video, num_heads, head_dim)
    ae = _FakeExpert(num_action_layers, d_action, num_heads, head_dim)
    mot = MoT(
        mixtures={"video": ve, "action": ae},
        mot_checkpoint_mixed_attn=False,
        joint_attn_every_k=joint_attn_every_k,
    ).eval()
    return mot


def _joint_full_mask(sv, sa):
    """FastWAMJoint-style mask: action attends full video + itself; video is
    bidirectional over itself; video never attends action."""
    total = sv + sa
    mask = torch.zeros((total, total), dtype=torch.bool)
    mask[:sv, :sv] = True          # video -> video
    mask[sv:, :sv] = True          # action -> full video
    mask[sv:, sv:] = True          # action -> action
    return mask


def _reference_joint_forward(mot, embeds, mask, freqs, ctx, t_mod):
    """Original joint-concat algorithm (pre-refactor), as an independent anchor."""
    tokens = dict(embeds)
    for li in range(mot.num_video_layers):  # dense equal-depth reference
        q_chunks, k_chunks, v_chunks, cached, seq_lens = [], [], [], {}, []
        for name in ("video", "action"):
            expert = mot.mixtures[name]
            block = expert.blocks[li]
            q, k, v, res, gmsa, smlp, scmlp, gmlp, ckpt = mot._build_expert_attention_io(
                expert=expert, block=block, x=tokens[name], freqs=freqs[name], t_mod=t_mod[name]
            )
            q_chunks.append(q); k_chunks.append(k); v_chunks.append(v)
            seq_lens.append(tokens[name].shape[1])
            cached[name] = (block, res, gmsa, smlp, scmlp, gmlp, ckpt)
        mixed = mot._mixed_attention(
            q_cat=torch.cat(q_chunks, 1), k_cat=torch.cat(k_chunks, 1),
            v_cat=torch.cat(v_chunks, 1), attention_mask=mask,
        )
        start = 0
        for name, sl in zip(("video", "action"), seq_lens):
            end = start + sl
            block, res, gmsa, smlp, scmlp, gmlp, ckpt = cached[name]
            tokens[name] = mot._apply_post_with_optional_checkpoint(
                block=block, residual_x=res, gate_msa=gmsa, shift_mlp=smlp, scale_mlp=scmlp,
                gate_mlp=gmlp, use_gradient_checkpointing=ckpt, mixed_slice=mixed[:, start:end, :],
                context_payload=ctx.get(name),
            )
            start = end
    return tokens


def _make_inputs(mot, B=2, sv=6, sa=3, d_video=16, d_action=8, head_dim=4):
    torch.manual_seed(1)
    embeds = {
        "video": torch.randn(B, sv, d_video),
        "action": torch.randn(B, sa, d_action),
    }
    freqs = {"video": _identity_freqs(sv, head_dim), "action": _identity_freqs(sa, head_dim)}
    t_mod = {"video": torch.randn(B, 6, d_video) * 0.1, "action": torch.randn(B, 6, d_action) * 0.1}
    ctx = {"video": None, "action": None}
    mask = _joint_full_mask(sv, sa)
    return embeds, mask, freqs, ctx, t_mod, sv, sa


def test_schedule_builder():
    f = MoT.build_interaction_schedule
    assert f(4, 4, 1) == [0, 1, 2, 3]          # dense equal-depth -> identity
    assert f(6, 6, 2) == [0, None, 2, None, 4, None]  # sparse equal-depth
    assert f(6, 3, 1) == [0, 2, 5]             # shallow action spread over video depth
    assert f(8, 1, 1) == [7]                   # single action layer -> deepest-ish video


def test_dense_equivalence_to_joint_concat():
    """every_k=1 + equal depth must reproduce the original joint-concat forward."""
    mot = _build(num_video_layers=4, num_action_layers=4, joint_attn_every_k=1)
    embeds, mask, freqs, ctx, t_mod, sv, sa = _make_inputs(mot)

    ref = _reference_joint_forward(mot, embeds, mask, freqs, ctx, t_mod)
    out = mot.forward(embeds_all=embeds, attention_mask=mask, freqs_all=freqs, context_all=ctx, t_mod_all=t_mod)

    assert torch.allclose(out["video"], ref["video"], atol=1e-5, rtol=1e-4)
    assert torch.allclose(out["action"], ref["action"], atol=1e-5, rtol=1e-4)


def test_train_forward_matches_inference_cache_path():
    """mot.forward (train) action output == prefill + forward_action_with_video_cache
    (inference) for the same schedule. This is the consistency C1 depends on."""
    for (lv, la, k) in [(4, 4, 1), (6, 6, 2), (6, 3, 1)]:
        mot = _build(num_video_layers=lv, num_action_layers=la, joint_attn_every_k=k)
        embeds, mask, freqs, ctx, t_mod, sv, sa = _make_inputs(mot)

        out = mot.forward(embeds_all=embeds, attention_mask=mask, freqs_all=freqs, context_all=ctx, t_mod_all=t_mod)

        video_kv = mot.prefill_video_cache(
            video_tokens=embeds["video"], video_freqs=freqs["video"], video_t_mod=t_mod["video"],
            video_context_payload=ctx["video"], video_attention_mask=mask[:sv, :sv],
        )
        assert len(video_kv) == lv
        action_out = mot.forward_action_with_video_cache(
            action_tokens=embeds["action"], action_freqs=freqs["action"], action_t_mod=t_mod["action"],
            action_context_payload=ctx["action"], video_kv_cache=video_kv,
            attention_mask=mask, video_seq_len=sv,
        )
        assert torch.allclose(out["action"], action_out, atol=1e-5, rtol=1e-4), f"mismatch for {(lv,la,k)}"


def test_heterogeneous_depth_runs_and_shapes():
    mot = _build(num_video_layers=6, num_action_layers=2, joint_attn_every_k=1)
    embeds, mask, freqs, ctx, t_mod, sv, sa = _make_inputs(mot)
    out = mot.forward(embeds_all=embeds, attention_mask=mask, freqs_all=freqs, context_all=ctx, t_mod_all=t_mod)
    assert out["video"].shape == embeds["video"].shape
    assert out["action"].shape == embeds["action"].shape


def test_head_dim_mismatch_rejected():
    ve = _FakeExpert(2, 16, num_heads=2, head_dim=4)
    ae = _FakeExpert(2, 8, num_heads=2, head_dim=8)  # different head_dim
    with pytest.raises(ValueError):
        MoT(mixtures={"video": ve, "action": ae}, mot_checkpoint_mixed_attn=False)
