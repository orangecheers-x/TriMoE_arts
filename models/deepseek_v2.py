





"""Inference-only DeepSeek-V2 model compatible with HuggingFace weights."""
import math
from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
import torch.distributed as dist
from transformers import PretrainedConfig

from layers.attention import MultiHeadSelfAttention
from layers.moe import MixtralMoE, MixtralMLP
from layers.layernorm import RMSNorm
from layers.linear import ReplicatedLinear
from layers.rotary_embedding import get_rope
from layers.attention import eager_attention_forward
from utils import default_weight_loader

from utils import maybe_prefix
from utils import (extract_layer_index, maybe_prefix, make_expert_params_mapping)
from utils import get_rank, register_attention_time, register_layer_times
from models.parallel_utils.parallel_state import get_expert_model_parallel_rank, get_expert_list, get_expert_model_parallel_world_size

import loguru
import time
from typing import List, Optional
import warnings

logger = loguru.logger


class DeepseekV2RotaryEmbedding(nn.Module):
    def __init__(self, config: PretrainedConfig, device=None):
        super().__init__()

        rope_scaling = getattr(config, 'rope_scaling', None)
        self.rope_type = (
            rope_scaling.get("rope_type", rope_scaling.get("type"))
            if rope_scaling is not None
            else "default"
        )

        self.max_seq_len_cached = getattr(config, 'max_position_embeddings', 8192)
        self.original_max_seq_len = self.max_seq_len_cached

        self.config = config



        rope_theta = getattr(config, 'rope_theta', 10000)
        qk_rope_head_dim = getattr(config, 'qk_rope_head_dim', 64)


        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, qk_rope_head_dim, 2).float() / qk_rope_head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq
        self.attention_scaling = 1.0

    @torch.no_grad()
    def forward(self, x, position_ids):

        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)

        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.to(x.device) @ position_ids_expanded).transpose(1, 2)
            freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
            freqs_cis = freqs_cis * self.attention_scaling

        return freqs_cis


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))


    freqs_cis = freqs_cis.unsqueeze(1).to(xq_.device)

    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3).type_as(xq)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3).type_as(xk)
    return xq_out, xk_out


class DeepseekV2SparseMoeBlock(nn.Module):

    def __init__(
        self,
        config: PretrainedConfig,
        groups: torch.Tensor,
        base_group: torch.Tensor,
        prefix: str = "",
        topk_p: float = 0.0,
        prune_mode: str = "prob",
        inter_node_cost: float = 8.0,
    ):
        super().__init__()
        self.tp_size = 1

        self.experts = MixtralMoE(num_experts=config.n_routed_experts,
                                top_k=config.num_experts_per_tok,
                                hidden_size=config.hidden_size,
                                intermediate_size=config.moe_intermediate_size,
                                groups=groups,
                                base_group=base_group,
                                prefix=f"{prefix}.experts",
                                topk_p=topk_p,
                                prune_mode=prune_mode,
                                inter_node_cost=inter_node_cost,
                                )

        self.gate = ReplicatedLinear(config.hidden_size,
                                     config.n_routed_experts,
                                     bias=False)

        intermediate_size = config.moe_intermediate_size * config.n_shared_experts
        self.shared_experts = MixtralMLP(
            hidden_size=config.hidden_size,
            intermediate_size=intermediate_size
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)


        router_logits, _ = self.gate(hidden_states)

        final_hidden_states = self.experts(hidden_states=hidden_states,
                                           router_logits=router_logits)


        if hasattr(self, 'shared_experts'):
            shared_output = self.shared_experts(hidden_states)
            final_hidden_states = final_hidden_states + shared_output


        return final_hidden_states.view(orig_shape)


class DeepseekV2Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        head_dim: Optional[int] = None,
        config: Optional[PretrainedConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = 1
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:


            assert self.total_num_kv_heads % tp_size == 0
        else:


            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or (hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings


        self.q_lora_rank = getattr(config, 'q_lora_rank', None)
        self.kv_lora_rank = getattr(config, 'kv_lora_rank', None)
        self.qk_rope_head_dim = getattr(config, 'qk_rope_head_dim', self.head_dim)
        self.qk_nope_head_dim = getattr(config, 'qk_nope_head_dim', 0)
        self.v_head_dim = getattr(config, 'v_head_dim', self.head_dim)
        self.attention_bias = getattr(config, 'attention_bias', False)

        self.q_proj = ReplicatedLinear(
            hidden_size,
            self.total_num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim),
            bias=False,
        )


        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=self.attention_bias,
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ReplicatedLinear(
            self.kv_lora_rank,
            self.total_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = ReplicatedLinear(
            self.total_num_heads * self.v_head_dim,
            hidden_size,
            bias=self.attention_bias,
        )
















        self.k_cache = None
        self.v_cache = None
        self.q_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.k_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.v_dim = self.v_head_dim
        self.softmax_scale = self.q_dim**-0.5
        scaling_factor = config.rope_scaling["factor"]
        mscale_all_dim = config.rope_scaling["mscale_all_dim"]

        def yarn_get_mscale(scale=1, mscale=1):
            if scale <= 1:
                return 1.0
            return 0.1 * mscale * math.log(scale) + 1.0

        mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
        self.softmax_scale = self.softmax_scale * mscale * mscale


    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        is_prefill: bool = False,
        position_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.q_dim)
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)



        q, _ = self.q_proj(hidden_states)

        q = q.view(query_shape).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)


        compressed_kv, _ = self.kv_a_proj_with_mqa(hidden_states)
        k_nope, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_nope = self.kv_a_layernorm(k_nope)
        k_nope, _ = self.kv_b_proj(k_nope)
        k_nope = k_nope.view(key_shape).transpose(1, 2)
        k_nope, value_states = torch.split(k_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)


        k_pe = k_pe.view(batch_size, 1, seq_length, self.qk_rope_head_dim)



        if position_embeddings is not None:
            q_pe, k_pe = apply_rotary_emb(q_pe, k_pe, position_embeddings.to(q_pe.device))
        else:

            logger.warning("position_embeddings not provided, using fallback method")


            pass




        k_pe = k_pe.expand(*k_nope.shape[:-1], -1)


        query_states = torch.cat((q_nope, q_pe), dim=-1)
        key_states = torch.cat((k_nope, k_pe), dim=-1)


        if is_prefill:
            self.k_cache = key_states
            self.v_cache = value_states
        else:

            self.k_cache = torch.cat((self.k_cache, key_states), dim=2)
            self.v_cache = torch.cat((self.v_cache, value_states), dim=2)



        if is_prefill:
            casual_mask = torch.tril(torch.ones((seq_length, seq_length), device=query_states.device)).view(1, 1, seq_length, seq_length)
        else:
            casual_mask = None



        attn_output, _ = eager_attention_forward(self, query_states, self.k_cache, self.v_cache, attention_mask=casual_mask, scaling=self.softmax_scale)

        attn_output = attn_output.reshape(batch_size, seq_length, -1)

        output, _ = self.o_proj(attn_output)

        return output


class DeepseekV2DecoderLayer(nn.Module):

    def __init__(
        self,
        config: PretrainedConfig,
        groups: torch.Tensor,
        base_group: torch.Tensor,
        prefix: str = "",
        topk_p: float = 0.0,
        prune_mode: str = "prob",
        inter_node_cost: float = 8.0,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)

        self.self_attn = DeepseekV2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            head_dim=getattr(config, "head_dim", None),
            prefix=f"{prefix}.self_attn",
            config=config,
        )


        first_k_dense_replace = getattr(config, 'first_k_dense_replace', 0)
        layer_idx = int(prefix.split('.')[-1]) if '.' in prefix else 0

        if layer_idx >= first_k_dense_replace:
            self.mlp = DeepseekV2SparseMoeBlock(config=config,
                                                prefix=f"{prefix}.mlp",
                                                groups=groups,
                                                base_group=base_group,
                                                topk_p=topk_p,
                                                prune_mode=prune_mode,
                                                inter_node_cost=inter_node_cost,
                                                )
        else:

            self.mlp = MixtralMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size
            )

        self.input_layernorm = RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        is_prefill: bool = False,
        position_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        dist.barrier()
        torch.cuda.synchronize()
        all_time_start = time.time_ns()
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        st_time = time.time_ns()
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            is_prefill=is_prefill,
            position_embeddings=position_embeddings,
        )

        hidden_states = residual + hidden_states
        torch.cuda.synchronize()
        ed_time = time.time_ns()
        attention_time = (ed_time - st_time) / 1_000_000
        logger.debug(f"Rank {get_rank()}, Self Attention Time: {attention_time} ms")


        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        dist.barrier()
        torch.cuda.nvtx.range_push("MLP")
        st_time = time.time_ns()

        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states
        torch.cuda.nvtx.range_pop()
        dist.barrier()
        torch.cuda.synchronize()
        ed_time = time.time_ns()
        moe_time = (ed_time - st_time) / 1_000_000
        logger.debug(f"Rank {get_rank()}, MLP Time: {moe_time} ms")


        layer_index = getattr(self, 'layer_idx', 0)
        sequence_length = hidden_states.shape[0] if len(hidden_states.shape) > 1 else 1
        register_layer_times((attention_time, moe_time, layer_index, sequence_length, ed_time - all_time_start))

        return hidden_states


class DeepseekV2Model(nn.Module):

    def __init__(self, *, config: PretrainedConfig, prefix: str = "", groups = None, base_group = None, topk_p: float = 0.0, prune_mode: str = "prob", inter_node_cost: float = 8.0):
        super().__init__()

        self.vocab_size = config.vocab_size

        self.layers = nn.ModuleList()
        for idx in range(config.num_hidden_layers):
            self.layers.add_module(f"{idx}", DeepseekV2DecoderLayer(
                config=config,
                prefix=f"{prefix}.layers.{idx}",
                groups=groups[idx] if groups is not None else None,
                base_group=base_group[idx] if base_group is not None else None,
                topk_p=topk_p,
                prune_mode=prune_mode,
                inter_node_cost=inter_node_cost
            ))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        self.rotary_emb = DeepseekV2RotaryEmbedding(config=config)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor] = None,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.get_input_embeddings(input_ids)


        position_embeddings = self.rotary_emb(hidden_states, positions)


        for idx, layer in enumerate(self.layers):
            time_st = time.time_ns()
            torch.cuda.nvtx.range_push(f"Layer {idx}")

            hidden_states = layer(positions, hidden_states, is_prefill, position_embeddings)
            torch.cuda.nvtx.range_pop()
            time_ed = time.time_ns()
            dist.barrier()
            logger.debug(f"Rank {get_rank()}, Layer: {(time_ed - time_st)/1_000_000} ms\n\n\n")
        hidden_states = self.norm(hidden_states)
        return hidden_states


class DeepseekV2ForCausalLM(nn.Module):

    fall_back_to_pt_during_load = False

    def __init__(self, *, config: PretrainedConfig, prefix: str = "", groups = None, base_group = None, topk_p: float = 0.0, prune_mode: str = "prob", inter_node_cost: float = 8.0):
        super().__init__()
        self.config = config
        self.groups = groups
        self.base_group = base_group
        self.model = DeepseekV2Model(config=config,
                                   prefix=maybe_prefix(prefix, "model"),
                                   groups=groups,
                                   base_group=base_group,
                                   topk_p=topk_p
                                   )
        self.lm_head = ReplicatedLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            return_bias=False
        )
        self.rank = get_expert_model_parallel_rank()
        self.ep_size = get_expert_model_parallel_world_size()

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor] = None,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions, inputs_embeds, is_prefill)
        return hidden_states

    def get_output_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        return logits

    def sample(
        self,
        logits: Optional[torch.Tensor]
    ):
        next_tokens = logits.argmax(dim=-1)
        return next_tokens
    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()



        if self.groups is not None:
            expert_id2posi = torch.argsort(self.groups, dim=-1)

        for name, loaded_weight in weights:
            if "mlp.experts." in name:
                layer_id = int(name.split(".layers.")[1].split(".")[0])
                if layer_id >= self.config.num_hidden_layers:
                    continue
                expert_id = int(name.split(".mlp.experts.")[1].split(".")[0])

                position = expert_id2posi[layer_id][expert_id].item()
                if position not in get_expert_list(self.rank, self.ep_size, self.config.n_routed_experts):
                    continue
                position %= (self.config.n_routed_experts // self.ep_size)
                para_name_prefix = f"model.layers.{layer_id}.mlp.experts"

                if name.endswith("gate_proj.weight"):
                    para_name = f"{para_name_prefix}.w1"
                    param = params_dict[para_name]
                    w1_mid_size = param.shape[1] // 2



                    param.data[position, :w1_mid_size, :].copy_(loaded_weight)
                elif name.endswith("down_proj.weight"):
                    para_name = f"{para_name_prefix}.w2"
                    param = params_dict[para_name]
                    param.data[position, :, :].copy_(loaded_weight)
                elif name.endswith("up_proj.weight"):
                    para_name = f"{para_name_prefix}.w1"
                    param = params_dict[para_name]
                    w1_mid_size = param.shape[1] // 2
                    param.data[position, w1_mid_size:, :].copy_(loaded_weight)
                else:
                    logger.warning(f"Unknown weight name {name} for MoE experts")
                    assert False, f"Unknown weight name {name} for MoE experts"
            else:
                if name not in params_dict.keys():
                    logger.error(f"Unknown weight name {name} for MoE experts")
                    try:
                        layer_id = int(name.split(".layers.")[1].split(".")[0])
                    except:
                        layer_id = -1
                    if layer_id < len(self.model.layers):
                        logger.warning(f"NOT LOADING {name}!!!, {len(self.model.layers)}, layer_id: {layer_id}")

                    logger.error(f"Unknown weight name {name} for MoE experts")
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if "gate.weight" in name:
                    layer_id = int(name.split(".layers.")[1].split(".")[0])
                    loaded_weight = loaded_weight[self.groups[layer_id], :]
                try:
                    weight_loader(param, loaded_weight)
                except Exception as e:
                    logger.warning(f"Failed to load {name} with weight loader: {e}")
            loaded_params.add(name)
        return loaded_params

    def test_all_weights(self):
        for name, param in self.named_parameters():
            if name.endswith(".weight") or name.endswith(".bias"):
                print(name, torch.mean(torch.abs(param)).item())

    def move_moe_to_device(self, device):
        """
        将所有MoE层的groups和basegroup移动到指定设备上

        Args:
            device: 目标设备，可以是torch.device对象或字符串
        """
        if isinstance(device, str):
            device = torch.device(device)


        if self.groups is not None:
            self.groups = self.groups.to(device)
            logger.info(f"Moved global groups to device: {device}")

        if self.base_group is not None:
            self.base_group = self.base_group.to(device)
            logger.info(f"Moved global base_group to device: {device}")


        for layer_idx, layer in enumerate(self.model.layers):

            if hasattr(layer.mlp, 'experts'):
                moe_layer = layer.mlp.experts


                if hasattr(moe_layer, 'groups') and moe_layer.groups is not None:
                    moe_layer.groups = moe_layer.groups.to(device)
                    logger.debug(f"Moved groups for layer {layer_idx} to device: {device}")


                if hasattr(moe_layer, 'base_group') and moe_layer.base_group is not None:
                    moe_layer.base_group = moe_layer.base_group.to(device)
                    logger.debug(f"Moved base_group for layer {layer_idx} to device: {device}")


                if hasattr(moe_layer, 'groups_rev') and moe_layer.groups_rev is not None:
                    moe_layer.groups_rev = moe_layer.groups_rev.to(device)
                    logger.debug(f"Moved groups_rev for layer {layer_idx} to device: {device}")

                if hasattr(moe_layer, 'base_group_rev') and moe_layer.base_group_rev is not None:
                    moe_layer.base_group_rev = moe_layer.base_group_rev.to(device)
                    logger.debug(f"Moved base_group_rev for layer {layer_idx} to device: {device}")


                if hasattr(moe_layer, 'recv_counts') and moe_layer.recv_counts is not None:
                    moe_layer.recv_counts = moe_layer.recv_counts.to(device)
                    logger.debug(f"Moved recv_counts for layer {layer_idx} to device: {device}")

        logger.info(f"Successfully moved all MoE groups and base_group to device: {device}")