























"""Inference-only Qwen3MoE model compatible with HuggingFace weights."""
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
from utils import default_weight_loader

from utils import maybe_prefix
from utils import (extract_layer_index, maybe_prefix, make_expert_params_mapping)
from utils import get_rank, register_attention_time, register_layer_times
from models.parallel_utils.parallel_state import get_expert_model_parallel_rank, get_expert_list, get_expert_model_parallel_world_size

import loguru
import time
from typing import List, Optional

logger = loguru.logger


class Qwen3MoeSparseMoeBlock(nn.Module):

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

        self.experts = MixtralMoE(num_experts=config.num_experts,
                                top_k=config.num_experts_per_tok,
                                hidden_size=config.hidden_size,
                                intermediate_size=config.moe_intermediate_size,
                                groups=groups,
                                base_group=base_group,
                                prefix=f"{prefix}.experts",
                                topk_p=topk_p,
                                prune_mode=prune_mode,
                                inter_node_cost=inter_node_cost,
                                norm_topk=True,
                                )

        self.gate = ReplicatedLinear(config.hidden_size,
                                     config.num_experts,
                                     bias=False)


    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)


        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(hidden_states=hidden_states,
                                           router_logits=router_logits)
        final_hidden_states = final_hidden_states
        return final_hidden_states.view(orig_shape)


class Qwen3MoeAttention(nn.Module):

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
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.q_proj = ReplicatedLinear(
            hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
        )
        self.k_proj = ReplicatedLinear(
            hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
        )
        self.v_proj = ReplicatedLinear(
            hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
        )

        self.o_proj = ReplicatedLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = MultiHeadSelfAttention(self.num_heads,
                              self.head_dim,
                              self.scaling,
                              num_kv_heads=self.num_kv_heads
                            )
        self.k_cache = None
        self.v_cache = None
        self.q_norm = RMSNorm(self.head_dim,
                                       eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim,
                                        eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        shape_with_head = (*input_shape, -1, self.head_dim)
        q, _ = self.q_proj(hidden_states)
        q = self.q_norm(q.view(shape_with_head)).view((*input_shape, -1))
        k, _ = self.k_proj(hidden_states)
        k = self.k_norm(k.view(shape_with_head)).view((*input_shape, -1))
        v, _ = self.v_proj(hidden_states)
        q, k = self.rotary_emb(positions, q, k)
        if is_prefill:
            self.k_cache = k
            self.v_cache = v
        else:


            self.k_cache = torch.cat((self.k_cache, k), dim=1)
            self.v_cache = torch.cat((self.v_cache, v), dim=1)

        attn_output = self.attn(q, self.k_cache, self.v_cache, is_prefill=is_prefill)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen3MoeDecoderLayer(nn.Module):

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
        max_position_embeddings = getattr(config, "max_position_embeddings",
                                          8192)
        self.self_attn = Qwen3MoeAttention(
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
        self.mlp = Qwen3MoeSparseMoeBlock(config=config,
                                            prefix=f"{prefix}.mlp",
                                            groups=groups,
                                            base_group=base_group,
                                            topk_p=topk_p,
                                            prune_mode=prune_mode,
                                            inter_node_cost=inter_node_cost,
                                            )

        self.input_layernorm = RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        is_prefill: bool = False,
    ) -> torch.Tensor:

        dist.barrier()
        torch.cuda.synchronize()
        all_time_start = time.time_ns()
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        st_time = time.time_ns()
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            is_prefill=is_prefill,
        )
        torch.cuda.synchronize()
        ed_time = time.time_ns()
        attention_time = (ed_time - st_time) / 1_000_000
        logger.debug(f"Rank {get_rank()}, Self Attention Time: {attention_time} ms")


        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        dist.barrier()
        torch.cuda.nvtx.range_push("MLP")
        st_time = time.time_ns()
        hidden_states = self.mlp(hidden_states)
        torch.cuda.nvtx.range_pop()
        dist.barrier()
        torch.cuda.synchronize()
        ed_time = time.time_ns()
        moe_time = (ed_time - st_time) / 1_000_000
        logger.debug(f"Rank {get_rank()}, rank {get_rank()}, MLP Time: {moe_time} ms")


        layer_index = getattr(self, 'layer_idx', 0)
        sequence_length = hidden_states.shape[0] if len(hidden_states.shape) > 1 else 1
        register_layer_times((attention_time, moe_time, layer_index, sequence_length, ed_time - all_time_start))

        return hidden_states, residual



class Qwen3MoeModel(nn.Module):

    def __init__(self, *, vllm_config: PretrainedConfig, prefix: str = "", groups = None, base_group = None, topk_p: float = 0.0, prune_mode: str = "prob", inter_node_cost: float = 8.0):
        super().__init__()

        config = vllm_config.model_config.hf_config

        self.vocab_size = config.vocab_size

        self.layers = nn.ModuleList()


        for idx in range(config.num_hidden_layers):
            self.layers.add_module(f"{idx}", Qwen3MoeDecoderLayer(config=config, prefix=f"{prefix}.layers.{idx}", groups=groups[idx], base_group=base_group[idx] if base_group is not None else None, topk_p=topk_p, prune_mode=prune_mode, inter_node_cost=inter_node_cost) )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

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
        residual = None

        for idx, layer in enumerate(self.layers):
            time_st = time.time_ns()
            torch.cuda.nvtx.range_push(f"Layer {idx}")
            hidden_states, residual = layer(positions, hidden_states, residual, is_prefill)
            torch.cuda.nvtx.range_pop()
            time_ed = time.time_ns()
            dist.barrier()
            logger.debug(f"Rank {get_rank()}, Layer: {(time_ed - time_st)/1_000_000} ms\n\n\n")
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3MoeForCausalLM(nn.Module):

    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: PretrainedConfig, prefix: str = "", groups = None, base_group = None, topk_p: float = 0.0, prune_mode: str = "prob", inter_node_cost: float = 8.0):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.groups = groups
        self.base_group = base_group
        self.model = Qwen3MoeModel(vllm_config=vllm_config,
                                   prefix=maybe_prefix(prefix, "model"),
                                   groups=groups,
                                   base_group=base_group,
                                   topk_p=topk_p,
                                   prune_mode=prune_mode,
                                   inter_node_cost=inter_node_cost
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

    def load_weights(self, weights: Iterable[Tuple[str,
                                                   torch.Tensor]]) -> Set[str]:

        params_dict = dict(self.named_parameters())




        loaded_params: Set[str] = set()
        expert_id2posi = torch.argsort(self.groups, dim=-1)

        for name, loaded_weight in weights:


            if '.mlp.experts.' in name:

                layer_id = int(name.split(".layers.")[1].split(".")[0])
                expert_id = int(name.split(".mlp.experts.")[1].split(".")[0])
                if layer_id >= self.config.num_hidden_layers:

                    continue
                position = expert_id2posi[layer_id][expert_id].item()
                if position not in get_expert_list(self.rank, self.ep_size, self.config.num_experts):
                    continue
                position %= (self.config.num_experts // self.ep_size)
                if name.endswith("gate_proj.weight"):
                    para_name = f"model.layers.{layer_id}.mlp.experts.w1"
                    param = params_dict[para_name]
                    w1_mid_size = param.shape[1] // 2
                    param.data[position, :w1_mid_size, :].copy_(loaded_weight)
                elif name.endswith("down_proj.weight"):
                    para_name = f"model.layers.{layer_id}.mlp.experts.w2"
                    param = params_dict[para_name]
                    param.data[position, :, :].copy_(loaded_weight)
                elif name.endswith("up_proj.weight"):
                    para_name = f"model.layers.{layer_id}.mlp.experts.w1"
                    param = params_dict[para_name]
                    w1_mid_size = param.shape[1] // 2
                    param.data[position, w1_mid_size:, :].copy_(loaded_weight)
                else:
                    logger.warning(f"Unknown weight name {name} for MoE experts")
                    assert False, f"Unknown weight name {name} for MoE experts"

            else:
                if name not in params_dict.keys():
                    try:
                        layer_id = int(name.split(".layers.")[1].split(".")[0])
                    except:
                        layer_id = -1
                    if layer_id < len(self.model.layers):
                        logger.warning(f"NOT LOADING {name}!!!")
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                if "gate" in name:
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