from typing import Optional
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.linear import ReplicatedLinear
import numpy as np
from models.parallel_utils.parallel_state import get_expert_model_parallel_rank, get_expert_model_parallel_world_size, get_device
import torch.distributed as dist
import loguru
from torch.nn.parameter import Parameter
import time
from utils import get_rank, get_world_size, register_num_tokens, register_calc_tokens, register_moe_debug_times
from kernels.fusedmoe import fused_moe
from layers.topk import  prune_experts,prune_experts_batch
from moe_capture import record_layer_capture

logger = loguru.logger
trigger_time = 0



class MixtralMLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int
    ) -> None:
        super().__init__()
        self.ffn_dim = intermediate_size
        self.hidden_dim = hidden_size

        self.gate_proj = ReplicatedLinear(self.hidden_dim,
                                   self.ffn_dim,
                                   bias=False)


        self.down_proj = ReplicatedLinear(self.ffn_dim,
                                   self.hidden_dim,
                                   bias=False)
        self.up_proj = ReplicatedLinear(self.hidden_dim,
                                   self.ffn_dim,
                                   bias=False)

        self.act_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w1_out, _ = self.gate_proj(hidden_states)
        w1_out = self.act_fn(w1_out)
        w3_out, _ = self.up_proj(hidden_states)
        current_hidden_states = w1_out * w3_out
        current_hidden_states, _ = self.down_proj(current_hidden_states)
        return current_hidden_states


class MixtralMoE(nn.Module):

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        groups: torch.Tensor,
        base_group: torch.Tensor,
        norm_topk: bool = False,
        prefix: str = "",
        topk_p: float = 0.0,
        prune_mode: str = "prob",
        inter_node_cost: float = 8.0
    ):
        super().__init__()
        self.num_total_experts = num_experts
        self.top_k = top_k
        self.rank = get_expert_model_parallel_rank()
        self.ep_size = get_expert_model_parallel_world_size()
        self.expert_per_rank = num_experts // self.ep_size

        if self.num_total_experts % self.ep_size != 0:
            raise ValueError(
                f"Number of experts {self.num_total_experts} must be "
                f"divisible by expert parallel size {self.ep_size}.")

        self.expert_indicies = np.array_split(range(
            self.num_total_experts), self.ep_size)[self.rank].tolist()







        self.w1 = Parameter(torch.zeros((len(self.expert_indicies), 2 * intermediate_size, hidden_size)))
        self.w2 = Parameter(torch.zeros((len(self.expert_indicies), hidden_size, intermediate_size)))
        self.groups = groups
        self.base_group = base_group
        self.groups_rev = torch.argsort(self.groups)
        self.base_group_rev = torch.argsort(self.base_group)
        self.topk_p = topk_p
        self.prune_mode = prune_mode
        self.inter_node_cost = inter_node_cost
        self.norm_topk = norm_topk
        self.recv_counts = torch.zeros((self.ep_size, ), dtype=torch.int64, device=self.groups.device)

        self.event5 = torch.cuda.Event(enable_timing=True)
        self.event6 = torch.cuda.Event(enable_timing=True)
        self.event7 = torch.cuda.Event(enable_timing=True)
        self.event8 = torch.cuda.Event(enable_timing=True)

    def get_expert_device(self, expert_idx: int) -> int:
        return expert_idx//(self.num_total_experts//self.ep_size)

    def get_sorted_length_for_each_element(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Get the sorted length for each element in the indices tensor.
        This is used to determine how many elements are routed to each expert.
        """
        sorted_indices, sorted_lengths = torch.unique_consecutive(
            indices, return_counts=True)
        sorted_lengths = sorted_lengths.to(torch.int64)
        return sorted_lengths[sorted_indices]

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:

        debug_start_total = time.time_ns()


        debug_start_setup = time.time_ns()
        num_total_tokens, hidden_dim = hidden_states.shape
        torch.cuda.synchronize()
        debug_end_setup = time.time_ns()
        debug_setup_time = (debug_end_setup - debug_start_setup) / 1_000_000


        debug_start_routing = time.time_ns()
        if True:
            routing_weights = torch.softmax(router_logits, dim=1)

            routing_weights, selected_experts = torch.topk(routing_weights,
                                                        self.top_k,
                                                        dim=-1)




            if self.norm_topk:
                routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
            torch.cuda.synchronize()
        debug_end_routing = time.time_ns()
        debug_routing_time = (debug_end_routing - debug_start_routing) / 1_000_000
        torch.set_printoptions(threshold=float('inf'))

        debug_start_prune = time.time_ns()
        if True:
            selected_experts, routing_weights = prune_experts_batch(
            selected_experts, routing_weights,
            dev_prob_thresh=self.topk_p,
            num_devices=self.ep_size,
            expert_per_device=self.expert_per_rank,
            prune_mode=self.prune_mode,
            inter_node_cost=self.inter_node_cost,
            group=self.groups,
            base_group=self.base_group,
            group_rev=self.groups_rev,
            base_group_rev=self.base_group_rev)
            torch.cuda.synchronize()
        debug_end_prune = time.time_ns()
        debug_prune_time = (debug_end_prune - debug_start_prune) / 1_000_000


        if getattr(self, "capture_enabled", False):
            record_layer_capture(self.layer_idx, selected_experts, routing_weights)

        debug_start_dispatch = time.time_ns()
        if True:
            device = hidden_states.device

            valid_mask = selected_experts.ne(-1)





            dispatch_idx = (((selected_experts // self.expert_per_rank)
            .unsqueeze(0) == torch.arange(self.ep_size, device=device).view(-1,1,1))
            & valid_mask.unsqueeze(0)).any(dim=2)
            send_tokens = dispatch_idx.sum(dim=1)
            gpus_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", self.ep_size))
            if gpus_per_node <= 0 or self.ep_size % gpus_per_node != 0:
                gpus_per_node = self.ep_size
            num_nodes = self.ep_size // gpus_per_node
            node_dispatch_idx = dispatch_idx.view(num_nodes, gpus_per_node, -1).any(dim=1)
            node_dpt = node_dispatch_idx.sum().item() / num_total_tokens
            torch.cuda.synchronize()
        debug_end_dispatch = time.time_ns()
        debug_dispatch_time = (debug_end_dispatch - debug_start_dispatch) / 1_000_000


        torch.cuda.nvtx.range_push("all_to_all-0")

        debug_start_all2all0 = time.time_ns()
        if True:
            dist.all_to_all_single(self.recv_counts, send_tokens, [1] * self.ep_size, [1] * self.ep_size)
        torch.cuda.synchronize()
        debug_end_all2all0 = time.time_ns()
        debug_all2all0_time = (debug_end_all2all0 - debug_start_all2all0) / 1_000_000
        torch.cuda.nvtx.range_pop()


        debug_start_token_prep = time.time_ns()
        if True:
            recv_counts_1 = self.recv_counts * (hidden_dim + self.top_k + self.top_k)
            send_counts_1 = send_tokens * (hidden_dim + self.top_k + self.top_k)
            buffer = torch.zeros((torch.sum(recv_counts_1), ), device=device, dtype=hidden_states.dtype)

            indices_tensor = torch.nonzero(dispatch_idx.view(-1), as_tuple=True)[0]
            indices_tensor %= dispatch_idx.shape[1]

            tokens_loop_idx = dispatch_idx.view(-1).nonzero()%num_total_tokens
            scattered_tokens = hidden_states.view(-1, hidden_dim)[tokens_loop_idx]
            scattered_idx = selected_experts.view(-1, self.top_k)[tokens_loop_idx].to(dtype=hidden_states.dtype)
            scattered_weights = routing_weights.view(-1, self.top_k)[tokens_loop_idx].to(dtype=hidden_states.dtype)
            send_0 = torch.cat([scattered_tokens, scattered_idx, scattered_weights], dim=-1).contiguous()

            torch.cuda.synchronize()
        debug_end_token_prep = time.time_ns()
        debug_token_prep_time = (debug_end_token_prep - debug_start_token_prep) / 1_000_000




        torch.cuda.nvtx.range_push("all_to_all-1")
        debug_start_all2all1 = time.time_ns()
        if True:
            dist.all_to_all_single(buffer, send_0.view(-1), recv_counts_1.tolist(), send_counts_1.tolist())
        torch.cuda.synchronize()
        debug_end_all2all1 = time.time_ns()
        debug_all2all1_time = (debug_end_all2all1 - debug_start_all2all1) / 1_000_000
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("expert_forward")



        debug_start_expert_prep = time.time_ns()
        if True:
            tokens = []
            expert_idxs = []
            routing_weights = []
            buffer = buffer.reshape((-1, hidden_dim + self.top_k + self.top_k))
            tokens = buffer[:, :hidden_dim].contiguous()
            expert_idxs = buffer[:, hidden_dim: hidden_dim + self.top_k].contiguous().to(dtype=torch.int64)
            routing_weights = buffer[:, hidden_dim + self.top_k: hidden_dim + self.top_k + self.top_k].contiguous()
            if self.rank == 0:
                expert_idxs[expert_idxs == -1] = self.expert_per_rank + 1
            else:
                expert_idxs[expert_idxs == -1] = 0
        dist.barrier()
        torch.cuda.synchronize()
        debug_end_expert_prep = time.time_ns()
        debug_expert_prep_time = (debug_end_expert_prep - debug_start_expert_prep) / 1_000_000



        st = time.time_ns()
        if True:
            if tokens.shape[0] == 0:
                results = torch.zeros((0, hidden_dim), device=device, dtype=hidden_states.dtype)
            else:
                results = self.simple_expert_compute_v2(
                    tokens,
                    routing_weights,
                    expert_idxs,
                    self.rank * self.expert_per_rank,
                    (self.rank+1) * self.expert_per_rank
                )
        torch.cuda.synchronize()
        debug_end_expert_compute = time.time_ns()
        debug_expert_compute_time = (debug_end_expert_compute - st) / 1_000_000
        if True:
            dist.barrier()
        torch.cuda.synchronize()
        ed = time.time_ns()
        debug_comp_and_barrier_time = (ed-st)/1e6

        debug_start_zero = time.time_ns()
        if True:
            expert_idxs_flat = expert_idxs.view(-1)
            a2a_2_tokens = torch.zeros((torch.sum(send_tokens), hidden_dim), device=device)
            send_counts_2 = send_tokens * hidden_dim
            recv_counts_2 = self.recv_counts * hidden_dim
            torch.cuda.synchronize()
        debug_end_zero = time.time_ns()
        debug_zero_time = (debug_end_zero - debug_start_zero) / 1_000_000

        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("all_to_all-2")

        debug_start_all2all2 = time.time_ns()
        if True:
            dist.all_to_all_single(a2a_2_tokens.view(-1), results.view(-1), send_counts_2.tolist(), recv_counts_2.tolist())
        torch.cuda.synchronize()
        debug_end_all2all2 = time.time_ns()
        debug_all2all2_time = (debug_end_all2all2 - debug_start_all2all2) / 1_000_000
        torch.cuda.nvtx.range_pop()


        debug_start_aggregation = time.time_ns()
        if True:
            indices_argsorted = torch.argsort(indices_tensor)
            sorted_tokens = a2a_2_tokens[indices_argsorted]
            lengths = self.get_sorted_length_for_each_element(indices_tensor[indices_argsorted])
            final_tensors = torch.segment_reduce(sorted_tokens, lengths=lengths, reduce='sum')
            torch.cuda.synchronize()
        debug_end_aggregation = time.time_ns()
        debug_aggregation_time = (debug_end_aggregation - debug_start_aggregation) / 1_000_000


        debug_start_calc_tokens = time.time_ns()
        if True:
            calc_tokens_num = ((expert_idxs_flat >= self.expert_per_rank * self.rank) & (expert_idxs_flat < self.expert_per_rank * (self.rank + 1))).sum().item()


            local_expert_indices = expert_idxs_flat - (self.rank * self.expert_per_rank)
            mask = (expert_idxs_flat >= self.rank * self.expert_per_rank) & (expert_idxs_flat < (self.rank + 1) * self.expert_per_rank)
            local_expert_indices = local_expert_indices[mask]
            expert_counts = torch.bincount(local_expert_indices, minlength=self.expert_per_rank)
            max_tokens_per_expert = torch.max(expert_counts).item()
            register_calc_tokens(calc_tokens_num)
        torch.cuda.synchronize()
        debug_end_calc_tokens = time.time_ns()
        debug_calc_tokens_time = (debug_end_calc_tokens - debug_start_calc_tokens) / 1_000_000

        logger.debug(f"Rank {get_rank()}, calc_tokens_num: {calc_tokens_num}, max_tokens_per_expert: {max_tokens_per_expert}, expert_compute_time: {debug_expert_compute_time}")


        debug_start_register = time.time_ns()
        register_num_tokens((torch.sum(send_tokens).item()/num_total_tokens, torch.max(send_tokens).item(), debug_all2all0_time, debug_all2all1_time, debug_all2all2_time, (ed-st)/1e6, 0 if tokens.shape[0] == 0 else calc_tokens_num/tokens.shape[0], node_dpt))
        torch.cuda.synchronize()
        debug_end_register = time.time_ns()
        debug_register_time = (debug_end_register - debug_start_register) / 1_000_000


        torch.cuda.synchronize()
        debug_end_total = time.time_ns()
        debug_total_time = (debug_end_total - debug_start_total) / 1_000_000


        debug_expert_compute_time = 0
        debug_barrier_time = 0
        register_moe_debug_times((
            debug_total_time,
            debug_setup_time,
            debug_routing_time,
            debug_prune_time,
            debug_dispatch_time,
            debug_token_prep_time,
            debug_all2all0_time,
            debug_all2all1_time,
            debug_expert_prep_time,
            debug_expert_compute_time,
            debug_barrier_time,
            debug_zero_time,
            debug_all2all2_time,
            debug_aggregation_time,
            debug_calc_tokens_time,
            debug_register_time,
            debug_comp_and_barrier_time,
        ))
        sum_times = debug_setup_time + debug_routing_time + debug_prune_time + debug_dispatch_time + debug_token_prep_time + debug_all2all0_time + debug_all2all1_time + debug_expert_prep_time + debug_expert_compute_time + debug_barrier_time + debug_zero_time + debug_all2all2_time + debug_aggregation_time + debug_calc_tokens_time + debug_register_time



















        return final_tensors

    def simple_expert_compute_v2(self,
                             tokens: torch.Tensor,
                             routing_weights: torch.Tensor,
                             expert_indices: torch.Tensor,
                             expert_st: int,
                             expert_ed: int) -> torch.Tensor:
        pass
        N8_tokens = tokens.repeat_interleave(self.top_k, dim=0)
        routing_weights_flat = routing_weights.view(-1)
        expert_idx_flat = expert_indices.view(-1)
        mask = (expert_idx_flat >= expert_st) & (expert_idx_flat < expert_ed)
        tokens_masked = N8_tokens[mask]
        routing_weights_masked = routing_weights_flat[mask]
        expert_idx_masked = expert_idx_flat[mask]
        results = fused_moe(tokens_masked,
                  self.w1,
                  self.w2,
                  routing_weights_masked.reshape(-1, 1),
                  expert_idx_masked.reshape(-1, 1),
                  1,
                  self.expert_per_rank * self.rank,
                  self.num_total_experts)
        N8_zeros = torch.zeros_like(N8_tokens)
        N8_zeros[mask] = results
        N8_zeros = N8_zeros.view(-1, self.top_k, tokens.shape[-1])
        results = torch.sum(N8_zeros, dim=1)
        return results

    def simple_expert_compute(self,
                             tokens: torch.Tensor,
                             routing_weights: torch.Tensor,
                             expert_indices: torch.Tensor,
                             expert_st: int,
                             expert_ed: int) -> torch.Tensor:
        """
        简单的专家计算函数：
        1. 提取每个专家需要计算的token形成大矩阵
        2. 按专家顺序进行矩阵乘法
        3. 按routing weights相加结果

        Args:
            tokens: (num_tokens, hidden_dim)
            routing_weights: (num_tokens, top_k)
            expert_indices: (num_tokens, top_k)

        Returns:
            (num_tokens, hidden_dim)
        """
        num_tokens, hidden_dim = tokens.shape
        device = tokens.device
        E = expert_ed-expert_st
        assert E == self.expert_per_rank


        output = torch.zeros_like(tokens)
        dispatch_idx = (expert_indices.unsqueeze(0) == torch.arange(expert_st, expert_ed).view(-1, 1, 1))
        weights_idx = dispatch_idx.to(torch.long).argmax(dim=2)
        dispatch_idx = dispatch_idx.any(dim=2)
        e_tokens = dispatch_idx.sum(dim=1).tolist()
        loop_idx = dispatch_idx.view(-1).nonzero()
        reordered_weights = weights_idx.view(-1)[loop_idx]
        loop_idx_mod = loop_idx%num_tokens
        reordered_tokens = tokens[loop_idx_mod]
        reordered_weights = routing_weights[loop_idx_mod, reordered_weights]
        temp_output = torch.zeros_like(reordered_tokens)
        revert_output = torch.zeros((E, num_tokens, hidden_dim))

        last = 0

        for local_expert_idx, num_tokens in zip(range(self.expert_per_rank), e_tokens):
            global_expert_idx = local_expert_idx + self.expert_per_rank * self.rank










            selected_tokens = reordered_tokens[last: last + num_tokens]
            selected_weights = reordered_weights[last: last + num_tokens]


            w1 = self.w1[local_expert_idx]
            w2 = self.w2[local_expert_idx]

            intermediate_dim = w1.shape[0] // 2


            up_proj = torch.matmul(selected_tokens, w1[intermediate_dim:].T)
            gate_proj = torch.matmul(selected_tokens, w1[:intermediate_dim].T)


            activated = torch.nn.functional.silu(gate_proj) * up_proj


            expert_output = torch.matmul(activated, w2.T)


            weighted_output = expert_output * selected_weights.unsqueeze(-1)


            temp_output[last: last + num_tokens] += weighted_output

            last += num_tokens
        revert_output.view(-1, hidden_dim)[loop_idx] = temp_output
        output = revert_output.sum(dim=0)
        return output
