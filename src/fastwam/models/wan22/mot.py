from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
        joint_attn_every_k: int = 1,
        interaction_schedule: Optional[list[Optional[int]]] = None,
    ):
        """Mixture-of-Transformers over a `video` expert and an `action` expert.

        The two experts are heterogeneous-friendly: they may differ in depth
        (`len(blocks)`) and hidden width, but MUST share `num_heads` and
        `attn_head_dim` because cross-expert joint attention concatenates Q/K/V
        along the sequence dim and runs a single `flash_attention` call.

        Cross-expert coupling is one-directional (action attends video; video
        never attends action). It is governed by an *interaction schedule*: for
        each action layer, either an int (the video layer whose cached K/V it
        joint-attends) or `None` (that action layer runs action-only self-attn).

        Args:
            joint_attn_every_k: Build a schedule where action layer `ai` is a
                joint layer iff `ai % joint_attn_every_k == 0` (k=1 => every
                layer, reproducing dense joint attention). Ignored when
                `interaction_schedule` is provided.
            interaction_schedule: Explicit per-action-layer schedule overriding
                `joint_attn_every_k`. Length must equal the action expert depth.
        """
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        if set(self.expert_order) != {"video", "action"}:
            raise NotImplementedError(
                "MoT interaction schedule currently supports exactly the "
                f"{{'video','action'}} experts; got {self.expert_order}."
            )
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        video_expert = self.mixtures["video"]
        action_expert = self.mixtures["action"]
        self.num_heads = video_expert.num_heads
        self.attn_head_dim = video_expert.attn_head_dim
        self.num_video_layers = len(video_expert.blocks)
        self.num_action_layers = len(action_expert.blocks)
        # Kept for backward compatibility (video is the backbone tower).
        self.num_layers = self.num_video_layers

        # head dims MUST match (shared flash_attention over concatenated seq);
        # depth is now allowed to differ (heterogeneous experts).
        if action_expert.num_heads != self.num_heads:
            raise ValueError(
                f"Experts must share num_heads; got video={self.num_heads} action={action_expert.num_heads}"
            )
        if action_expert.attn_head_dim != self.attn_head_dim:
            raise ValueError(
                "Experts must share attn_head_dim; "
                f"got video={self.attn_head_dim} action={action_expert.attn_head_dim}"
            )

        if interaction_schedule is not None:
            if len(interaction_schedule) != self.num_action_layers:
                raise ValueError(
                    f"`interaction_schedule` length {len(interaction_schedule)} != "
                    f"action depth {self.num_action_layers}."
                )
            for vi in interaction_schedule:
                if vi is not None and not (0 <= vi < self.num_video_layers):
                    raise ValueError(
                        f"interaction_schedule video layer {vi} out of range "
                        f"[0,{self.num_video_layers})."
                    )
            self.joint_attn_every_k = None
            self.interaction_schedule = list(interaction_schedule)
        else:
            self.joint_attn_every_k = int(joint_attn_every_k)
            self.interaction_schedule = self.build_interaction_schedule(
                self.num_video_layers, self.num_action_layers, self.joint_attn_every_k
            )

        logger.info(
            f"Initialized MoT: video_layers={self.num_video_layers}, "
            f"action_layers={self.num_action_layers}, "
            f"joint_layers={sum(v is not None for v in self.interaction_schedule)}/"
            f"{self.num_action_layers}, schedule={self.interaction_schedule}"
        )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    @staticmethod
    def build_interaction_schedule(
        num_video_layers: int,
        num_action_layers: int,
        joint_attn_every_k: int,
    ) -> list[Optional[int]]:
        """Map each action layer to a video layer to joint-attend (or None=solo).

        Action layer `ai` is a joint layer iff `ai % joint_attn_every_k == 0`
        (so `ai=0` is always joint => action always sees video at least once).
        A joint action layer attends the video layer at the proportionally
        matching depth; when depths are equal it is simply `ai`.
        """
        if joint_attn_every_k < 1:
            raise ValueError(f"joint_attn_every_k must be >= 1, got {joint_attn_every_k}")
        if num_video_layers < 1 or num_action_layers < 1:
            raise ValueError("expert depths must be >= 1")

        schedule: list[Optional[int]] = []
        for ai in range(num_action_layers):
            if ai % joint_attn_every_k != 0:
                schedule.append(None)
                continue
            if num_action_layers == num_video_layers:
                vi = ai
            elif num_action_layers == 1:
                vi = num_video_layers - 1
            else:
                vi = round(ai * (num_video_layers - 1) / (num_action_layers - 1))
            schedule.append(int(min(num_video_layers - 1, max(0, vi))))
        return schedule

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def _run_video_stack(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
        cache_layers: Optional[set[int]] = None,
    ) -> tuple[torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
        """Run the video expert through all its layers (video-only self-attn).

        The video tower never attends the action tower, so this is a standalone
        forward. Shared by `forward` (training) and `prefill_video_cache`
        (inference).

        Args:
            cache_layers: Video layer indices whose K/V to keep. `None` caches
                every layer (used by `prefill_video_cache`); a subset (the
                schedule's referenced video layers) is used by training `forward`
                to avoid retaining unused activations.

        Returns:
            (final_video_tokens, cache) where `cache` maps video layer index ->
            {"k","v"} for the requested layers.
        """
        expert = self.mixtures["video"]
        x = video_tokens
        cache: dict[int, dict[str, torch.Tensor]] = {}
        for layer_idx in range(self.num_video_layers):
            block = expert.blocks[layer_idx]
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            if cache_layers is None or layer_idx in cache_layers:
                cache[layer_idx] = {"k": k, "v": v}
        return x, cache

    def _run_action_stack(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache,
        action_self_mask: torch.Tensor,
        action_joint_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Run the action expert, joint-attending video K/V per interaction schedule.

        Each action layer either does action-only self-attention (schedule entry
        `None`) or joint-attends the cached K/V of its mapped video layer. Shared
        by `forward` (training) and `forward_action_with_video_cache` (inference).

        Args:
            video_kv_cache: Indexable by video layer id (list or dict) -> {"k","v"}.
            action_self_mask: `[Sa, Sa]` action->action mask (solo layers).
            action_joint_mask: `[Sa, Sv+Sa]` action->[video,action] mask (joint layers).
            video_seq_len: `Sv`, for validating cached K/V length.
        """
        expert = self.mixtures["action"]
        x = action_tokens
        for ai in range(self.num_action_layers):
            block = expert.blocks[ai]
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            video_layer = self.interaction_schedule[ai]
            if video_layer is None:
                # Solo layer: action attends only itself.
                mixed = self._mixed_attention(
                    q_cat=q_action,
                    k_cat=k_action,
                    v_cat=v_action,
                    attention_mask=action_self_mask,
                )
            else:
                layer_cache = video_kv_cache[video_layer]
                if "k" not in layer_cache or "v" not in layer_cache:
                    raise ValueError(f"`video_kv_cache[{video_layer}]` must contain `k` and `v`.")
                k_video = layer_cache["k"]
                v_video = layer_cache["v"]
                if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                    raise ValueError(
                        f"`video_kv_cache[{video_layer}]` seq len mismatch, expected {video_seq_len}."
                    )
                # Joint layer: action queries attend cached video K/V then action K/V.
                k_cat = torch.cat([k_video, k_action], dim=1)
                v_cat = torch.cat([v_video, v_action], dim=1)
                mixed = self._mixed_attention(
                    q_cat=q_action,
                    k_cat=k_cat,
                    v_cat=v_cat,
                    attention_mask=action_joint_mask,
                )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_video_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        _, cache = self._run_video_stack(
            video_tokens=video_tokens,
            video_freqs=video_freqs,
            video_t_mod=video_t_mod,
            video_context_payload=video_context_payload,
            video_attention_mask=video_attention_mask,
            cache_layers=None,
        )
        # Return a dense per-layer list (video layers 0..num_video_layers-1).
        return [cache[layer_idx] for layer_idx in range(self.num_video_layers)]

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_video_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_video_layers} video layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Query rows are always the action rows; solo layers restrict keys to the
        # action block, joint layers span [video, action].
        action_joint_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]
        action_self_mask = attention_mask[video_seq_len:total_seq_len, video_seq_len:total_seq_len]

        return self._run_action_stack(
            action_tokens=action_tokens,
            action_freqs=action_freqs,
            action_t_mod=action_t_mod,
            action_context_payload=action_context_payload,
            video_kv_cache=video_kv_cache,
            action_self_mask=action_self_mask,
            action_joint_mask=action_joint_mask,
            video_seq_len=int(video_seq_len),
        )

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        for required in ("video", "action"):
            if required not in embeds_all:
                raise ValueError(f"Missing expert tokens for '{required}'")
            if required not in freqs_all:
                raise ValueError(f"Missing expert freqs for '{required}'")
            if required not in t_mod_all:
                raise ValueError(f"Missing expert t_mod for '{required}'")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        video_tokens = embeds_all["video"]
        action_tokens = embeds_all["action"]
        video_seq_len = int(video_tokens.shape[1])
        action_seq_len = int(action_tokens.shape[1])
        total_seq = video_seq_len + action_seq_len
        if attention_mask.shape[0] != total_seq:
            raise ValueError(
                "Attention mask seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
            )

        # Slice the joint mask into the sub-masks each stack needs. Token layout
        # is [video, action] everywhere (matches concat order in the cache path).
        video_self_mask = attention_mask[:video_seq_len, :video_seq_len]
        action_self_mask = attention_mask[video_seq_len:total_seq, video_seq_len:total_seq]
        action_joint_mask = attention_mask[video_seq_len:total_seq, :total_seq]

        # Video tower is independent of action: run it fully, caching only the
        # layers the interaction schedule will attend (keeps activation memory low).
        needed_video_layers = {vi for vi in self.interaction_schedule if vi is not None}
        video_out, video_kv_cache = self._run_video_stack(
            video_tokens=video_tokens,
            video_freqs=freqs_all["video"],
            video_t_mod=t_mod_all["video"],
            video_context_payload=context_all.get("video"),
            video_attention_mask=video_self_mask,
            cache_layers=needed_video_layers,
        )

        action_out = self._run_action_stack(
            action_tokens=action_tokens,
            action_freqs=freqs_all["action"],
            action_t_mod=t_mod_all["action"],
            action_context_payload=context_all.get("action"),
            video_kv_cache=video_kv_cache,
            action_self_mask=action_self_mask,
            action_joint_mask=action_joint_mask,
            video_seq_len=video_seq_len,
        )

        return {"video": video_out, "action": action_out}
