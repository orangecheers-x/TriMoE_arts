
import json
from typing import Optional

class HFConfig:
    def __init__(self, config_dict):
        self.architectures = config_dict.get("architectures", [])
        self.attention_dropout = config_dict.get("attention_dropout", 0.0)
        self.bos_token_id = config_dict.get("bos_token_id", 0)
        self.decoder_sparse_step = config_dict.get("decoder_sparse_step", 1)
        self.eos_token_id = config_dict.get("eos_token_id", 0)
        self.hidden_act = config_dict.get("hidden_act", "silu")
        self.hidden_size = config_dict.get("hidden_size", 3584)
        self.initializer_range = config_dict.get("initializer_range", 0.02)
        self.intermediate_size = config_dict.get("intermediate_size", 18944)
        self.max_position_embeddings = config_dict.get("max_position_embeddings", 32768)
        self.max_window_layers = config_dict.get("max_window_layers", 28)
        self.model_type = config_dict.get("model_type", "qwen2_moe")
        self.moe_intermediate_size = config_dict.get("moe_intermediate_size", 2560)
        self.norm_topk_prob = config_dict.get("norm_topk_prob", False)
        self.num_attention_heads = config_dict.get("num_attention_heads", 28)
        self.num_experts = config_dict.get("num_experts", 64)
        self.num_experts_per_tok = config_dict.get("num_experts_per_tok", 8)
        self.num_hidden_layers = config_dict.get("num_hidden_layers", 28)
        self.num_key_value_heads = config_dict.get("num_key_value_heads", 4)
        self.output_router_logits = config_dict.get("output_router_logits", False)
        self.rms_norm_eps = config_dict.get("rms_norm_eps", 1e-06)
        self.rope_theta = config_dict.get("rope_theta", 1000000.0)
        self.router_aux_loss_coef = config_dict.get("router_aux_loss_coef", 0.001)
        self.shared_expert_intermediate_size = config_dict.get("shared_expert_intermediate_size", 20480)
        self.sliding_window = config_dict.get("sliding_window", 65536)
        self.tie_word_embeddings = config_dict.get("tie_word_embeddings", False)
        self.torch_dtype = config_dict.get("torch_dtype", "bfloat16")
        self.transformers_version = config_dict.get("transformers_version", "4.40.1")
        self.use_cache = config_dict.get("use_cache", True)
        self.use_sliding_window = config_dict.get("use_sliding_window", False)
        self.vocab_size = config_dict.get("vocab_size", 151936)
        self.head_dim = config_dict.get("head_dim", None)


class ModelConfig:
    def __init__(self, hf_config: HFConfig):
        self.hf_config = hf_config

class Qwen3Config:
    def __init__(self, config_path):
        self.load_config(config_path)


    def load_config(self, config_path):
        with open(config_path, "r") as f:
            config_dict = json.load(f)


        hf_config = HFConfig(config_dict)


        model_config = ModelConfig(hf_config=hf_config)


        self.model_config = model_config

class DeepseekV2Config:

    def __init__(self, config_dict):

        self.vocab_size = config_dict.get("vocab_size", 32000)
        self.hidden_size = config_dict.get("hidden_size", 4096)
        self.intermediate_size = config_dict.get("intermediate_size", 11008)
        self.num_hidden_layers = config_dict.get("num_hidden_layers", 32)
        self.num_attention_heads = config_dict.get("num_attention_heads", 32)
        self.num_key_value_heads = config_dict.get("num_key_value_heads", None)
        self.hidden_act = config_dict.get("hidden_act", "silu")
        self.max_position_embeddings = config_dict.get("max_position_embeddings", 2048)
        self.initializer_range = config_dict.get("initializer_range", 0.02)
        self.rms_norm_eps = config_dict.get("rms_norm_eps", 1e-6)
        self.use_cache = config_dict.get("use_cache", True)
        self.pad_token_id = config_dict.get("pad_token_id", None)
        self.bos_token_id = config_dict.get("bos_token_id", 1)
        self.eos_token_id = config_dict.get("eos_token_id", 2)
        self.tie_word_embeddings = config_dict.get("tie_word_embeddings", False)


        self.attention_bias = config_dict.get("attention_bias", False)
        self.attention_dropout = config_dict.get("attention_dropout", 0.0)
        self.mlp_bias = config_dict.get("mlp_bias", False)


        self.first_k_dense_replace = config_dict.get("first_k_dense_replace", 0)
        self.kv_lora_rank = config_dict.get("kv_lora_rank", 512)
        self.q_lora_rank = config_dict.get("q_lora_rank", 1536)


        self.n_group = config_dict.get("n_group", None)
        self.n_routed_experts = config_dict.get("n_routed_experts", 64)
        self.n_shared_experts = config_dict.get("n_shared_experts", 2)
        self.num_experts_per_tok = config_dict.get("num_experts_per_tok", None)
        self.moe_intermediate_size = config_dict.get("moe_intermediate_size", 1407)


        self.qk_nope_head_dim = config_dict.get("qk_nope_head_dim", 128)
        self.qk_rope_head_dim = config_dict.get("qk_rope_head_dim", 64)
        self.v_head_dim = config_dict.get("v_head_dim", 128)
        self.head_dim = self.qk_rope_head_dim


        self.routed_scaling_factor = config_dict.get("routed_scaling_factor", 1.0)
        self.topk_group = config_dict.get("topk_group", None)
        self.topk_method = config_dict.get("topk_method", "greedy")


        self.rope_theta = config_dict.get("rope_theta", 10000.0)
        self.rope_scaling = config_dict.get("rope_scaling", None)


        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

