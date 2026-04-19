import torch
import torch.nn as nn
import loguru
logger = loguru.logger

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, num_heads, head_dim, scaling, num_kv_heads):
        super(MultiHeadSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.embed_size = num_heads * head_dim
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_heads // num_kv_heads


        self.scale = scaling

    def forward(self, Q, K, V, is_prefill=False):
        if is_prefill:
            batch_size, seq_length = Q.size()[:2]
            embed_size = self.embed_size

            casual_mask = torch.tril(torch.ones((seq_length, seq_length), device=Q.device)).view(1, 1, seq_length, seq_length)
            Q = Q.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
            V = V.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.num_queries_per_kv > 1:
                K = torch.repeat_interleave(K, self.num_queries_per_kv, dim=1)
                V = torch.repeat_interleave(V, self.num_queries_per_kv, dim=1)

            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
            attn_scores = attn_scores.masked_fill(casual_mask == 0, float('-inf'))
            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_output = torch.matmul(attn_weights, V)
            attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, embed_size)
        else:
            assert Q.shape[1] == 1
            assert K.shape == V.shape
            batch_size, seq_length = K.size()[:2]
            embed_size = self.embed_size

            Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
            V = V.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.num_queries_per_kv > 1:
                K = torch.repeat_interleave(K, self.num_queries_per_kv, dim=1)
                V = torch.repeat_interleave(V, self.num_queries_per_kv, dim=1)

            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_output = torch.matmul(attn_weights, V)
            attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, 1, embed_size)


        return attn_output

def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):

    key_states = key
    value_states = value


    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling

    if attention_mask is not None:



        attn_weights = attn_weights.masked_fill(attention_mask == 0, float('-inf'))


    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

    attn_output = torch.matmul(attn_weights, value_states)

    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights
