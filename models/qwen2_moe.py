























"""Inference-only Qwen2MoE model compatible with HuggingFace weights."""
from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from layers.attention import MultiHeadSelfAttention
from layers.moe import MixtralMoE, MixtralMLP
from layers.layernorm import RMSNorm
from layers.linear import ReplicatedLinear
from layers.rotary_embedding import get_rope
from utils import default_weight_loader

from utils import maybe_prefix
from utils import (extract_layer_index, maybe_prefix, make_expert_params_mapping)
from models.parallel_utils.parallel_state import get_expert_model_parallel_rank, get_expert_list, get_expert_model_parallel_world_size

import loguru

logger = loguru.logger


class Qwen2MoeSparseMoeBlock(nn.Module):

    def __init__(
        self,
        config: PretrainedConfig,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = 1

        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}.")
        self.experts = MixtralMoE(num_experts=config.num_experts,
                                top_k=config.num_experts_per_tok,
                                hidden_size=config.hidden_size,
                                intermediate_size=config.moe_intermediate_size,
                                prefix=f"{prefix}.experts"
                                )

        self.gate = ReplicatedLinear(config.hidden_size,
                                     config.num_experts,
                                     bias=False)
        self.shared_expert = MixtralMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
        )

        self.shared_expert_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            return_bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)
        shared_output = self.shared_expert(hidden_states)
        shared_output = F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_output


        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(hidden_states=hidden_states,
                                           router_logits=router_logits)
        final_hidden_states = final_hidden_states + shared_output
        return final_hidden_states.view(orig_shape)


class Qwen2MoeAttention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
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
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.q_proj = ReplicatedLinear(
            hidden_size,
            self.total_num_heads * self.head_dim,
            bias=True,
        )
        self.k_proj = ReplicatedLinear(
            hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=True,
        )
        self.v_proj = ReplicatedLinear(
            hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=True,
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

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)
        k, _ = self.k_proj(hidden_states)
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


class Qwen2MoeDecoderLayer(nn.Module):

    def __init__(
        self,
        config: PretrainedConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        max_position_embeddings = getattr(config, "max_position_embeddings",
                                          8192)
        self.self_attn = Qwen2MoeAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = Qwen2MoeSparseMoeBlock(config=config,
                                            prefix=f"{prefix}.mlp")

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

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            is_prefill=is_prefill,
        )


        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual



class Qwen2MoeModel(nn.Module):

    def __init__(self, *, vllm_config: PretrainedConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config

        self.vocab_size = config.vocab_size

        self.layers = nn.ModuleList()
        for idx in range(config.num_hidden_layers):
            self.layers.add_module(f"{idx}", Qwen2MoeDecoderLayer(config=config, prefix=f"{prefix}.layers.{idx}") )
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

        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual, is_prefill)

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen2MoeForCausalLM(nn.Module):

    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: PretrainedConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = Qwen2MoeModel(vllm_config=vllm_config,
                                   prefix=maybe_prefix(prefix, "model"))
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


        for name, loaded_weight in weights:

            if '.mlp.experts.' in name or 'shared_expert' in name:

                if "shared_expert" not in name:
                    expert_id = int(name.split(".mlp.experts.")[1].split(".")[0])
                    if expert_id not in get_expert_list(self.rank, self.ep_size, self.config.num_experts):
                        continue

                name = name.replace('.experts.','.experts.experts.').replace("up_proj", "w3").replace("down_proj", "w2").replace("gate_proj", "w1")

                param = params_dict[name]



                weight_loader = param.weight_loader
                weight_loader(param,
                                loaded_weight,
                                name)
            else:
                if name not in params_dict.keys():
                    print(f"NOT LOADING {name}!!!")
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params