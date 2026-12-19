"""Standalone PyTorch reference implementation of Qwen4 text decoder.

Equations and tensor names match Hugging Face transformers
`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` and the official
`Qwen/Qwen4-35B-A3B` Safetensors checkpoint layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int = 1234
) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


@dataclass(frozen=True)
class TinyQwen4Config:
    """Matches Swift `Qwen4Config.tinyReference()` field-for-field."""

    model_type: str = "qwen4_moe_text"
    hidden_size: int = 64
    num_hidden_layers: int = 4
    layer_types: tuple[str, ...] = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
    full_attention_interval: int = 4
    vocab_size: int = 256
    max_position_embeddings: int = 1024
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    hc_count: int = 4
    hc_lowrank: int = 16
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    partial_rotary_factor: float = 0.5
    output_gate_type: str = "sigmoid"
    rope_theta: float = 10000.0
    mrope_section: tuple[int, ...] = (3, 3, 2)
    indexer_budget: int = 32
    indexer_compress_ratio: int = 2
    indexer_head_dim: int = 16
    indexer_kv_heads: int = 1
    indexer_n_heads: int = 2
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 16
    linear_num_key_heads: int = 2
    linear_num_value_heads: int = 4
    linear_value_head_dim: int = 16
    mamba_ssm_dtype: str = "float32"
    num_experts: int = 8
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 32
    shared_expert_intermediate_size: int = 32
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 64
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    ngram_vocab_size_base: int = 1024
    heads_per_ngram: int = 4
    split_ngram_parts: int = 2
    make_ngram_vocab_size_divisible_by: int = 16
    norm_topk_prob: bool = True
    seed: int = 1234

    def to_config_json(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "layer_types": list(self.layer_types),
            "full_attention_interval": self.full_attention_interval,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "hc_count": self.hc_count,
            "hc_lowrank": self.hc_lowrank,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "partial_rotary_factor": self.partial_rotary_factor,
            "output_gate_type": self.output_gate_type,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": list(self.mrope_section),
                "partial_rotary_factor": self.partial_rotary_factor,
                "rope_theta": self.rope_theta,
                "rope_type": "default",
            },
            "indexer_budget": self.indexer_budget,
            "indexer_compress_ratio": self.indexer_compress_ratio,
            "indexer_head_dim": self.indexer_head_dim,
            "indexer_kv_heads": self.indexer_kv_heads,
            "indexer_n_heads": self.indexer_n_heads,
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_value_head_dim": self.linear_value_head_dim,
            "mamba_ssm_dtype": self.mamba_ssm_dtype,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            "ple_layer_ids": list(self.ple_layer_ids),
            "ple_embed_dim": self.ple_embed_dim,
            "ple_conv_kernel_size": self.ple_conv_kernel_size,
            "ngram_size": self.ngram_size,
            "ngram_vocab_size_base": self.ngram_vocab_size_base,
            "heads_per_ngram": self.heads_per_ngram,
            "split_ngram_parts": self.split_ngram_parts,
            "make_ngram_vocab_size_divisible_by": self.make_ngram_vocab_size_divisible_by,
            "mtp": {
                "hybrid": True,
                "layer_types": ["full_attention"],
                "num_hidden_layers": 1,
                "rope_theta": self.rope_theta,
            },
        }


class Qwen4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        group_size = self.group_size if self.group_size is not None else x.shape[-1]
        y = x.float().unflatten(-1, (-1, group_size))
        variance = y.pow(2).mean(dim=-1, keepdim=True)
        y = y * torch.rsqrt(variance + self.eps)
        return (y.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        y = x.float()
        variance = y.pow(2).mean(dim=-1, keepdim=True)
        y = y * torch.rsqrt(variance + self.eps) * self.weight.float()
        act = torch.sigmoid(gate.float()) if self.activation == "sigmoid" else F.silu(gate.float())
        return (y * act).to(x.dtype)


class Qwen4GatedResidual(nn.Module):
    def __init__(self, config: TinyQwen4Config, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_width = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(hc_width, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_width, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_width, self.hc_count, bias=False) if use_combine else None
        )

    def forward(
        self, hyper_input: torch.Tensor, trace: dict[str, torch.Tensor] | None = None, prefix: str = ""
    ):
        normed = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (mix * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)

        if trace is not None:
            trace[f"{prefix}.normed"] = normed.detach().clone()
            trace[f"{prefix}.mixed_input"] = mixed_input.detach().clone()

        if self.block_inject_weight is None:
            return mixed_input

        injection_weights = 2.0 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        if trace is not None:
            trace[f"{prefix}.injection_weights"] = injection_weights.detach().clone()
        return mixed_input, hyper_input, injection_weights


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config: TinyQwen4Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=config.linear_conv_kernel_dim,
            groups=self.conv_dim,
            padding=config.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen4RMSNormGated(
            self.head_v_dim, eps=config.rms_norm_eps, activation=config.output_gate_type
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[..., :seq_len]).transpose(1, 2)

        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        v = v.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        beta = torch.sigmoid(self.in_proj_b(hidden_states)).float()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias.float())

        if self.num_k_heads != self.num_v_heads:
            repeat = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)

        q = _l2norm(q.transpose(1, 2).float()) * (self.head_k_dim ** -0.5)
        k = _l2norm(k.transpose(1, 2).float())
        v = v.transpose(1, 2).float()
        beta = beta.transpose(1, 2)
        g = g.transpose(1, 2)

        state = torch.zeros(
            batch_size, self.num_v_heads, self.head_k_dim, self.head_v_dim, dtype=torch.float32
        )
        out = torch.zeros_like(v)
        for t in range(seq_len):
            q_t, k_t, v_t = q[:, :, t], k[:, :, t], v[:, :, t]
            state = state * g[:, :, t].exp()[..., None, None]
            kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
            delta = (v_t - kv_mem) * beta[:, :, t].unsqueeze(-1)
            state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            out[:, :, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)

        out = out.transpose(1, 2).contiguous().reshape(-1, self.head_v_dim)
        out = self.norm(out, z.reshape(-1, self.head_v_dim))
        out = out.reshape(batch_size, seq_len, self.value_dim)
        return self.out_proj(out)


def _apply_partial_rope(
    q: torch.Tensor, k: torch.Tensor, rotary_dim: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len = q.shape[2]
    half = rotary_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)[None, None, :, :]
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)[None, None, :, :]

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([-x2, x1], dim=-1)

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_out = torch.cat([q_rot * cos + rotate_half(q_rot) * sin, q_pass], dim=-1)
    k_out = torch.cat([k_rot * cos + rotate_half(k_rot) * sin, k_pass], dim=-1)
    return q_out, k_out


class Qwen4Attention(nn.Module):
    def __init__(self, config: TinyQwen4Config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = int(round(config.head_dim * config.partial_rotary_factor))
        self.rope_theta = config.rope_theta
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        q_and_gate = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(batch_size, seq_len, -1)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_partial_rope(q, k, self.rotary_dim, self.rope_theta)

        repeat = self.num_heads // self.num_kv_heads
        k_exp = k.repeat_interleave(repeat, dim=1)
        v_exp = v.repeat_interleave(repeat, dim=1)

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scaling
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)

        attn_out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().reshape(batch_size, seq_len, -1)
        attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out)


class Qwen4SparseMoE(nn.Module):
    def __init__(self, config: TinyQwen4Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_size = config.hidden_size

        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts_gate_up_proj = nn.Parameter(
            torch.empty(config.num_experts, 2 * config.moe_intermediate_size, config.hidden_size)
        )
        self.experts_down_proj = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size, config.moe_intermediate_size)
        )
        self.shared_gate_proj = nn.Linear(config.hidden_size, config.shared_expert_intermediate_size, bias=False)
        self.shared_up_proj = nn.Linear(config.hidden_size, config.shared_expert_intermediate_size, bias=False)
        self.shared_down_proj = nn.Linear(config.shared_expert_intermediate_size, config.hidden_size, bias=False)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)

        router_logits = self.gate(flat)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_weights, top_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)

        routed = torch.zeros_like(flat)
        for token_idx in range(flat.shape[0]):
            x = flat[token_idx : token_idx + 1]
            for slot in range(self.top_k):
                expert_idx = int(top_indices[token_idx, slot].item())
                weight = top_weights[token_idx, slot]
                gate_up = F.linear(x, self.experts_gate_up_proj[expert_idx])
                g, u = gate_up.chunk(2, dim=-1)
                h = F.silu(g) * u
                out = F.linear(h, self.experts_down_proj[expert_idx])
                routed[token_idx] += (out * weight).squeeze(0)

        shared = self.shared_down_proj(F.silu(self.shared_gate_proj(flat)) * self.shared_up_proj(flat))
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * shared
        return (routed + shared).reshape(batch_size, seq_len, hidden_dim)


class Qwen4PLELayer(nn.Module):
    def __init__(self, config: TinyQwen4Config, ple_layer_index: int = 0):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (config.ngram_size - 1) * config.heads_per_ngram
        self.eos_token_id = config.eos_token_id
        self.split_ngram_parts = config.split_ngram_parts
        head_dim = config.ple_embed_dim // self.ngram_heads

        head_vocab_sizes = []
        head_offsets = []
        total_vocab = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(config.ngram_vocab_size_base - 1, global_head_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab)
            total_vocab += size

        divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab = math.ceil(total_vocab / divisor) * divisor
        self.register_buffer(
            "layer_multipliers",
            _build_layer_multipliers(config.vocab_size, config.ngram_size, ple_layer_index, config.seed),
        )
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(head_vocab_sizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(head_offsets, dtype=torch.long))
        self.ngram_embedding = nn.Embedding(padded_vocab, head_dim)

        hc_width = self.hc_count * self.hidden_size
        self.key_proj = nn.Linear(config.ple_embed_dim, hc_width, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(hc_width, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4RMSNorm(hc_width, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4RMSNorm(hc_width, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv_dilation = config.ngram_size
        self.conv1d = nn.Conv1d(
            hc_width,
            hc_width,
            kernel_size=config.ple_conv_kernel_size,
            groups=hc_width,
            dilation=self.conv_dilation,
            bias=False,
        )

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        prev_eos_inc = torch.cummax(eos_positions, dim=1).values
        prev_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), prev_eos_inc[:, :-1]], dim=1)
        segment_start = prev_eos + 1
        pos_in_seg = positions.unsqueeze(0) - segment_start
        src_pos = positions - shift
        shifted = token_ids.gather(dim=1, index=src_pos.clamp_min(0).unsqueeze(0).expand(batch_size, -1))
        valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor, trace: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        context_len = self.ngram_size - 1
        prev_ctx = input_ids.new_full((input_ids.shape[0], context_len), self.eos_token_id)
        history = torch.cat([prev_ctx, input_ids.long()], dim=-1)
        shifted = [self._shift_right_ignore_eos(history, s) for s in range(self.ngram_size)]

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.layer_multipliers[pos])
            sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes.view(1, 1, -1)) + offsets.view(1, 1, -1)
            blocks.append(ids)

        ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
        embeddings = self.ngram_embedding(ngram_ids).flatten(-2)
        if trace is not None:
            trace["layer.1.ple_embed"] = embeddings.detach().clone()

        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)

        gated_normed = self.norm_conv(gated_value).transpose(1, 2)
        left_pad = (self.conv1d.kernel_size[0] - 1) * self.conv_dilation
        conv_out = F.silu(self.conv1d(F.pad(gated_normed, (left_pad, 0)))).transpose(1, 2)
        return gated_value + conv_out


class TinyQwen4Model(nn.Module):
    def __init__(self, config: TinyQwen4Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList()
        for layer_idx in range(config.num_hidden_layers):
            layer = nn.ModuleDict()
            layer["attn_hyper_connection"] = Qwen4GatedResidual(config, use_combine=True)
            layer["mlp_hyper_connection"] = Qwen4GatedResidual(config, use_combine=True)
            if config.layer_types[layer_idx] == "linear_attention":
                layer["linear_attn"] = Qwen4GatedDeltaNet(config)
            else:
                layer["self_attn"] = Qwen4Attention(config)
            layer["mlp"] = Qwen4SparseMoE(config)
            if (layer_idx + 1) in config.ple_layer_ids:
                ple_idx = config.ple_layer_ids.index(layer_idx + 1)
                layer["ple"] = Qwen4PLELayer(config, ple_layer_index=ple_idx)
            self.layers.append(layer)
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def export_official_state_dict(self) -> dict[str, torch.Tensor]:
        """Export tensors with exact official `Qwen/Qwen4-35B-A3B` Safetensors keys."""
        out: dict[str, torch.Tensor] = {
            "model.language_model.embed_tokens.weight": self.embed_tokens.weight.detach().contiguous(),
            "lm_head.weight": self.lm_head.weight.detach().contiguous(),
            "model.language_model.hyper_connection_mixer.hc_norm.weight": self.hyper_connection_mixer.hc_norm.weight.detach().contiguous(),
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": self.hyper_connection_mixer.input_mix_weight_down.weight.detach().contiguous(),
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": self.hyper_connection_mixer.input_mix_weight_up.weight.detach().contiguous(),
        }
        for idx, layer in enumerate(self.layers):
            p = f"model.language_model.layers.{idx}"
            for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
                hc = layer[hc_name]
                out[f"{p}.{hc_name}.hc_norm.weight"] = hc.hc_norm.weight.detach().contiguous()
                out[f"{p}.{hc_name}.input_mix_weight_down.weight"] = hc.input_mix_weight_down.weight.detach().contiguous()
                out[f"{p}.{hc_name}.input_mix_weight_up.weight"] = hc.input_mix_weight_up.weight.detach().contiguous()
                out[f"{p}.{hc_name}.block_inject_weight.weight"] = hc.block_inject_weight.weight.detach().contiguous()
            if "linear_attn" in layer:
                la = layer["linear_attn"]
                out[f"{p}.linear_attn.in_proj_qkv.weight"] = la.in_proj_qkv.weight.detach().contiguous()
                out[f"{p}.linear_attn.in_proj_z.weight"] = la.in_proj_z.weight.detach().contiguous()
                out[f"{p}.linear_attn.in_proj_a.weight"] = la.in_proj_a.weight.detach().contiguous()
                out[f"{p}.linear_attn.in_proj_b.weight"] = la.in_proj_b.weight.detach().contiguous()
                out[f"{p}.linear_attn.conv1d.weight"] = la.conv1d.weight.detach().contiguous()
                out[f"{p}.linear_attn.dt_bias"] = la.dt_bias.detach().contiguous()
                out[f"{p}.linear_attn.A_log"] = la.A_log.detach().contiguous()
                out[f"{p}.linear_attn.norm.weight"] = la.norm.weight.detach().contiguous()
                out[f"{p}.linear_attn.out_proj.weight"] = la.out_proj.weight.detach().contiguous()
            else:
                sa = layer["self_attn"]
                out[f"{p}.self_attn.q_proj.weight"] = sa.q_proj.weight.detach().contiguous()
                out[f"{p}.self_attn.k_proj.weight"] = sa.k_proj.weight.detach().contiguous()
                out[f"{p}.self_attn.v_proj.weight"] = sa.v_proj.weight.detach().contiguous()
                out[f"{p}.self_attn.o_proj.weight"] = sa.o_proj.weight.detach().contiguous()
                out[f"{p}.self_attn.q_norm.weight"] = sa.q_norm.weight.detach().contiguous()
                out[f"{p}.self_attn.k_norm.weight"] = sa.k_norm.weight.detach().contiguous()

            mlp = layer["mlp"]
            out[f"{p}.mlp.gate.weight"] = mlp.gate.weight.detach().contiguous()
            out[f"{p}.mlp.experts.gate_up_proj"] = mlp.experts_gate_up_proj.detach().contiguous()
            out[f"{p}.mlp.experts.down_proj"] = mlp.experts_down_proj.detach().contiguous()
            out[f"{p}.mlp.shared_expert.gate_proj.weight"] = mlp.shared_gate_proj.weight.detach().contiguous()
            out[f"{p}.mlp.shared_expert.up_proj.weight"] = mlp.shared_up_proj.weight.detach().contiguous()
            out[f"{p}.mlp.shared_expert.down_proj.weight"] = mlp.shared_down_proj.weight.detach().contiguous()
            out[f"{p}.mlp.shared_expert_gate.weight"] = mlp.shared_expert_gate.weight.detach().contiguous()

            if "ple" in layer:
                ple = layer["ple"]
                out[f"{p}.ple.key_proj.weight"] = ple.key_proj.weight.detach().contiguous()
                out[f"{p}.ple.value_proj.weight"] = ple.value_proj.weight.detach().contiguous()
                out[f"{p}.ple.norm_key.weight"] = ple.norm_key.weight.detach().contiguous()
                out[f"{p}.ple.norm_query.weight"] = ple.norm_query.weight.detach().contiguous()
                out[f"{p}.ple.norm_conv.weight"] = ple.norm_conv.weight.detach().contiguous()
                out[f"{p}.ple.conv1d.weight"] = ple.conv1d.weight.detach().contiguous()
                out[f"{p}.ple.ple_embedding.layer_multipliers"] = ple.layer_multipliers.detach().contiguous()
                out[f"{p}.ple.ple_embedding.ngram_heads_vocab_sizes"] = ple.ngram_heads_vocab_sizes.detach().contiguous()
                out[f"{p}.ple.ple_embedding.ngram_heads_offsets"] = ple.ngram_heads_offsets.detach().contiguous()
                shards = torch.chunk(ple.ngram_embedding.weight.detach(), ple.split_ngram_parts, dim=0)
                for shard_idx, shard in enumerate(shards):
                    out[f"{p}.ple.ple_embedding.ngram_embedding.shard_{shard_idx}.weight"] = shard.contiguous()
        return out

    @torch.no_grad()
    def forward_with_trace(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        trace: dict[str, torch.Tensor] = {"input_ids": input_ids.to(torch.int64).contiguous()}
        embeds = self.embed_tokens(input_ids)
        trace["embed_tokens_out"] = embeds.detach().contiguous()

        hidden_states = embeds.repeat(1, 1, self.config.hc_count)
        trace["hc_initial"] = hidden_states.detach().contiguous()

        for idx, layer in enumerate(self.layers):
            if "ple" in layer:
                ple_out = layer["ple"](hidden_states, input_ids, trace=trace)
                trace[f"layer.{idx}.ple_out"] = ple_out.detach().contiguous()
                hidden_states = hidden_states + ple_out

            mixed, hyper_input, inject = layer["attn_hyper_connection"](
                hidden_states, trace=trace if idx == 0 else None, prefix=f"layer.{idx}.attn_hc"
            )
            if "linear_attn" in layer:
                block_out = layer["linear_attn"](mixed)
                trace[f"layer.{idx}.linear_attn_out"] = block_out.detach().contiguous()
            else:
                block_out = layer["self_attn"](mixed)
                trace[f"layer.{idx}.self_attn_out"] = block_out.detach().contiguous()

            hidden_states = hyper_input + (block_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
            trace[f"layer.{idx}.after_attn"] = hidden_states.detach().contiguous()

            mixed, hyper_input, inject = layer["mlp_hyper_connection"](hidden_states)
            mlp_out = layer["mlp"](mixed)
            trace[f"layer.{idx}.mlp_out"] = mlp_out.detach().contiguous()
            hidden_states = hyper_input + (mlp_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
            trace[f"layer.{idx}.out"] = hidden_states.detach().contiguous()

        final_hidden = self.hyper_connection_mixer(hidden_states)
        trace["final_hidden"] = final_hidden.detach().contiguous()
        logits = self.lm_head(final_hidden)
        trace["logits"] = logits.detach().contiguous()
        next_token = logits[:, -1, :].argmax(dim=-1).to(torch.int64)
        trace["next_token_id"] = next_token.detach().contiguous()
        return trace
