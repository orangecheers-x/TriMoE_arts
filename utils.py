import torch
from typing import Any, Dict, Optional, List, Tuple
import importlib
import loguru
import numpy as np
import os

logger = loguru.logger

def get_p95_average(l, return_filtered=False) -> float:
    """计算去除离群值后的平均值"""
    def mean_without_outliers(data):
        arr = np.array(data)


        mean = np.mean(arr)

        upper_bound = 5*mean


        filtered = arr[arr <= upper_bound]


        if return_filtered:
            return float(filtered.mean()) if len(filtered) > 0 else None, filtered
        else:
            return float(filtered.mean()) if len(filtered) > 0 else None

    if len(l) > 40:
        return mean_without_outliers(l[20:])
    elif len(l) > 5:
        return mean_without_outliers(l[5:])
    elif len(l) > 1:
        return mean_without_outliers(l[1:])
    elif len(l) > 0:
        return mean_without_outliers(l)
    else:
        if return_filtered:
            return 0.0, []
        else:
            return 0.0

rank = -1
local_rank = -1

def get_rank():
    global rank
    if rank == -1:
        rank = int(torch.distributed.get_rank())
    return rank

def get_local_rank():
    global local_rank
    if local_rank == -1:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    return local_rank

world_size = -1
def get_world_size():
    global world_size
    if world_size == -1:
        world_size = int(torch.distributed.get_world_size())
    return world_size

def set_weight_attrs(
    weight: torch.Tensor,
    weight_attrs: Optional[Dict[str, Any]],
):
    """Set attributes on a weight tensor.

    This method is used to set attributes on a weight tensor. This method
    will not overwrite existing attributes.

    Args:
        weight: The weight tensor.
        weight_attrs: A dictionary of attributes to set on the weight tensor.
    """
    if weight_attrs is None:
        return
    for key, value in weight_attrs.items():
        assert not hasattr(
            weight, key), (f"Overwriting existing tensor attribute: {key}")










        setattr(weight, key, value)

def resolve_obj_by_qualname(qualname: str) -> Any:
    """
    Resolve an object by its fully qualified name.
    """
    module_name, obj_name = qualname.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)


def extract_layer_index(layer_name: str) -> int:
    """
    Extract the layer index from the module name.
    Examples:
    - "encoder.layers.0" -> 0
    - "encoder.layers.1.self_attn" -> 1
    - "2.self_attn" -> 2
    - "model.encoder.layers.0.sub.1" -> ValueError
    """
    subnames = layer_name.split(".")
    int_vals: List[int] = []
    for subname in subnames:
        try:
            int_vals.append(int(subname))
        except ValueError:
            continue
    assert len(int_vals) == 1, (f"layer name {layer_name} should"
                                " only contain one integer")
    return int_vals[0]

def maybe_prefix(prefix: str, name: str) -> str:
    """Add a prefix to a name if the prefix is non-empty.

    Args:
        prefix: The prefix to add. If empty, no prefix will be added.
        name: The name to potentially prefix.

    Returns:
        The string "prefix.name" if prefix was non-empty, otherwise just "name".
    """
    return name if not prefix else f"{prefix}.{name}"

def make_expert_params_mapping(
        ckpt_gate_proj_name: str, ckpt_down_proj_name: str,
        ckpt_up_proj_name: str,
        num_experts: int) -> List[Tuple[str, str, int, str]]:

    temp_map = {
        ckpt_gate_proj_name: "experts.w1_",
        ckpt_down_proj_name: "experts.w2_",
        ckpt_up_proj_name: "experts.w3_",
    }
    return [

        (temp_map[weight_name], f"experts.{expert_id}.{weight_name}.", expert_id)
        for expert_id in range(num_experts) for shard_id, weight_name in [
            ("w1", ckpt_gate_proj_name),
            ("w2", ckpt_down_proj_name),
            ("w3", ckpt_up_proj_name),
        ]
    ]

def default_weight_loader(param: torch.Tensor,
                          loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    try:
        if param.numel() == 1 and loaded_weight.numel() == 1:



            param.data.fill_(loaded_weight.item())
        else:
            assert param.size() == loaded_weight.size(), (
                f"Attempted to load weight ({loaded_weight.size()}) "
                f"into parameter ({param.size()})")

            param.data.copy_(loaded_weight)
    except Exception:


        raise

def print_memory(info: Optional[str] = None) -> None:
    rank = get_local_rank()
    logger.debug(f"\nGPU:{rank} Memory Info: {info}")
    device = torch.cuda.current_device()
    allocated_memory = torch.cuda.memory_allocated(device) / (1024 ** 3)
    reserved_memory = torch.cuda.memory_reserved(device) / (1024 ** 3)

comm_tokens = []
def register_num_tokens(data_tuple):
    global comm_tokens
    comm_tokens += [data_tuple]
calc_tokens = []

def register_calc_tokens(data):
    global calc_tokens
    calc_tokens += [data]


layer_times = []

def register_layer_times(data_tuple):
    """
    记录层级时间数据
    data_tuple格式: (attention_time, moe_time, layer_index, sequence_length, all_time)
    """
    global layer_times
    layer_times += [data_tuple]

def get_avg_layer_times():
    """获取平均层级时间"""
    global layer_times
    if not layer_times:
        return (0,) * (len(layer_times[0]) if layer_times else 0)


    sums = [0] * len(layer_times[0])
    count = len(layer_times)


    for time_tuple in layer_times:
        for i, val in enumerate(time_tuple):
            sums[i] += val


    averages = tuple(sum_val / count for sum_val in sums)
    return averages


moe_debug_times = []

def register_moe_debug_times(data_tuple):
    """
    记录MoE调试计时数据
    data_tuple格式: (total_time, routing_time, dispatch_time, token_prep_time,
                   all2all0_time, all2all1_time, expert_compute_time,
                   all2all2_time, aggregation_time)
    """
    global moe_debug_times
    moe_debug_times += [data_tuple]

def get_avg_moe_debug_times():
    """获取MoE调试计时的平均值，使用get_p95_average函数"""
    global moe_debug_times
    if not moe_debug_times:
        return (0,) * 10



    averages = []
    for i in range(len(moe_debug_times[0])):

        values = [time_tuple[i] for time_tuple in moe_debug_times]

        avg_val = get_p95_average(values)
        averages.append(avg_val)

    return tuple(averages)

def get_avg_num_tokens():
    global comm_tokens
    if not comm_tokens:
        return (0,) * (len(comm_tokens[0]) if comm_tokens else 0)


    sums = [0] * len(comm_tokens[0])
    count = len(comm_tokens)


    for token_tuple in comm_tokens:
        for i, val in enumerate(token_tuple):
            sums[i] += val


    averages = tuple(sum_val / count for sum_val in sums)
    return averages

WARPS_PER_SM = {
    (8, 0): 64,
    (8, 6): 48,
    (8, 7): 48,
    (8, 9): 48,
    (9, 0): 64,
    (10, 0): 64,
    (10, 1): 48,
    (12, 0): 48,
}
device_props = None
def get_device_props(device=None):
    global device_props
    if device_props is not None:
        return device_props

    if device is None:
        device = torch.cuda.current_device()

    props = torch.cuda.get_device_properties(device)

    warps_per_sm = WARPS_PER_SM.get((props.major, props.minor), 32)
    out = dict(
        multi_processor_count=props.multi_processor_count,
        warps_per_sm=warps_per_sm,
    )
    device_props = out
    return out

attention_times = []

def register_attention_time(time: float):
    global attention_times
    attention_times.append(time)

def get_attention_times():
    global attention_times
    if not attention_times:
        return 0.0
    avg_time = sum(attention_times) / len(attention_times)
    return avg_time

def clear_all_times():
    global attention_times
    global layer_times
    global moe_debug_times
    global comm_tokens
    global calc_tokens
    attention_times.clear()
    layer_times.clear()
    moe_debug_times.clear()
    comm_tokens.clear()
    calc_tokens.clear()
