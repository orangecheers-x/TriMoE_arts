"""expert and data parallel groups."""

import itertools
import torch



















































def get_expert_model_parallel_world_size():
    """Return world size for the expert model parallel group."""
    return torch.distributed.get_world_size()





def get_expert_model_parallel_rank():
    """Return my rank for the tensor model parallel group."""
    return torch.distributed.get_rank()

def get_device():
    return torch.device(f'cuda:{torch.cuda.current_device()}')

def get_expert_list(rank, word_size, num_experts):
    """Get the list of experts for a given rank."""

    num_experts_per_rank = num_experts // word_size


    start_idx = rank * num_experts_per_rank
    end_idx = start_idx + num_experts_per_rank


    expert_list = list(range(start_idx, end_idx))

    return expert_list

