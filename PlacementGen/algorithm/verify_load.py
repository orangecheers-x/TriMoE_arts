import numpy as np
import torch
import argparse
import os
import glob
import re
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


parser = argparse.ArgumentParser(description="Expert Load Verification")

parser.add_argument('--group', type=str)
parser.add_argument('--groups', type=str)
parser.add_argument('--data', type=str)
parser.add_argument('--layers', type=int)
parser.add_argument('--devices', type=int)
parser.add_argument('--num_experts', type=int)
parser.add_argument('--num_data', type=int, default=2000)
parser.add_argument('--num_nodes', type=int, default=1)

args = parser.parse_args()


num_devices = args.devices
num_data = args.num_data
num_experts = args.num_experts
num_tokens_per_r = 500
expert_per_device = num_experts // num_devices

pt = torch.load(args.data, mmap=torch.cpu)

print(len(pt.keys()))


def get_sample_indices_from_pt(data_pt):
    sample_indices = []
    for key in data_pt.keys():
        key_str = str(key)
        if not key_str.startswith("expert_dicts_"):
            continue
        suffix = key_str[len("expert_dicts_"):]
        if suffix.isdigit():
            sample_indices.append(int(suffix))
    sample_indices.sort()
    return sample_indices


sample_indices = get_sample_indices_from_pt(pt)[:args.num_data]
if not sample_indices:
    raise ValueError("No expert_dicts_* keys found in data pt")


def load_expert_counts(num, layer_id):
    sample = pt[f"expert_dicts_{num}"]
    if isinstance(sample, dict):
        layer_key = f"layer_{layer_id}"
        if layer_key in sample:
            return sample[layer_key].cpu().long()
        if layer_id in sample:
            return sample[layer_id].cpu().long()
        layer_id_str = str(layer_id)
        if layer_id_str in sample:
            return sample[layer_id_str].cpu().long()
        raise KeyError(f"Layer {layer_id} not found in expert_dicts_{num}")
    return sample[layer_id].cpu().long()


def build_default_group(num_experts, num_devices):
    expert_per_device = num_experts // num_devices
    return [
        [x for x in range(group_id * expert_per_device, (group_id + 1) * expert_per_device)]
        for group_id in range(num_devices)
    ]

def fully_vectorized_unique_rows(tensor, pad_value=-1):

    N, K = tensor.shape
    device = tensor.device
    dtype = tensor.dtype
    
    sorted_tensor, _ = torch.sort(tensor, dim=1)
    
    valid_mask = sorted_tensor != pad_value
    unique_mask = valid_mask.clone()
    unique_mask[:, 1:] = valid_mask[:, 1:] & (
        (sorted_tensor[:, 1:] != sorted_tensor[:, :-1]) | (~valid_mask[:, :-1])
    )
    
    target_positions = torch.cumsum(unique_mask, dim=1) - 1
    
    result = torch.full((N, K), pad_value, dtype=dtype, device=device)
    
    batch_idx = torch.arange(N, device=device).unsqueeze(1).expand(-1, K)
    
    mask_flat = unique_mask.flatten()
    batch_flat = batch_idx.flatten()[mask_flat]
    pos_flat = target_positions.flatten()[mask_flat]
    val_flat = sorted_tensor.flatten()[mask_flat]
    
    result[batch_flat, pos_flat] = val_flat
    result = result.view(-1)
    result = result[result != pad_value]
    
    return result


def calc_avg_nodes_per_token(devices_per_token, num_nodes, num_devices, pad_value=-1):
    if num_nodes <= 1:
        return 1.0
    if num_devices % num_nodes != 0:
        raise ValueError(f"num_devices={num_devices} must be divisible by num_nodes={num_nodes}")

    devices_per_node = num_devices // num_nodes
    valid_mask = devices_per_token != pad_value
    nodes_per_token = torch.full_like(devices_per_token, pad_value)
    nodes_per_token[valid_mask] = devices_per_token[valid_mask] // devices_per_node
    sorted_nodes, _ = torch.sort(nodes_per_token, dim=1)
    valid_node_mask = sorted_nodes != pad_value
    unique_mask = valid_node_mask.clone()
    unique_mask[:, 1:] = valid_node_mask[:, 1:] & (
        (sorted_nodes[:, 1:] != sorted_nodes[:, :-1]) | (~valid_node_mask[:, :-1])
    )
    unique_node_cnt = unique_mask.sum(dim=1).float()
    return unique_node_cnt.mean().item()


def calc_max_over_avg(loads):
    avg_load = loads.mean()
    if avg_load <= 0:
        return float("inf")
    return (loads.max() / avg_load).item()


def get_step_id(path):
    match = re.search(r"steps_(\d+)\.pt$", os.path.basename(path))
    return int(match.group(1)) if match else -1


def get_group_paths():
    if args.groups:
        paths = glob.glob(os.path.join(args.groups, "*.pt"))
        return sorted(paths, key=lambda path: (get_step_id(path), path))
    if args.group:
        return [args.group]
    raise ValueError("Either --group or --groups must be provided")


def calc_avg_devices_per_token(devices_per_token, pad_value=-1):
    sorted_devices, _ = torch.sort(devices_per_token, dim=1)
    valid_mask = sorted_devices != pad_value
    unique_mask = valid_mask.clone()
    unique_mask[:, 1:] = valid_mask[:, 1:] & (
        (sorted_devices[:, 1:] != sorted_devices[:, :-1]) | (~valid_mask[:, :-1])
    )
    return unique_mask.sum(dim=1).float().mean().item()


def calc_group_metrics_from_layer_tensor(layer_tensor, groups):
    layer_num_devices = len(groups)
    layer_num_experts = len(torch.tensor(groups).view(-1))
    layer_expert_per_device = layer_num_experts // layer_num_devices
    groups_flat = torch.tensor(groups).view(-1)
    groups_rev = torch.argsort(groups_flat).view(-1)

    calc_token_count = torch.zeros((layer_num_devices,), dtype=torch.float)
    flat_tensor = layer_tensor.flatten()
    mask = flat_tensor != -1
    devices_flat = groups_rev[flat_tensor[mask]] // layer_expert_per_device
    calc_token_count.index_add_(0, devices_flat, torch.ones_like(devices_flat, dtype=torch.float))

    devices_per_token = torch.full(layer_tensor.shape, -1, dtype=torch.long)
    devices_per_token.view(-1)[mask] = devices_flat

    m2a = calc_max_over_avg(calc_token_count)
    dpt = calc_avg_devices_per_token(devices_per_token)
    npt = calc_avg_nodes_per_token(devices_per_token, args.num_nodes, layer_num_devices)
    return m2a, dpt, npt


def verify_groups_fast():
    group_paths = get_group_paths()
    groups_per_step = [(path, torch.load(path)) for path in group_paths]
    if not groups_per_step:
        raise ValueError(f"No group files found in {args.groups}")

    num_layers = len(groups_per_step[0][1])
    if args.layers is not None:
        num_layers = min(num_layers, args.layers)

    summaries = {
        path: {"m2a": 0.0, "dpt": 0.0, "npt": 0.0}
        for path, _ in groups_per_step
    }

    for layer_id in range(num_layers):
        print(f"Layer {layer_id}", flush=True)
        layer_tensor = torch.cat(
            [load_expert_counts(idx, layer_id) for idx in sample_indices],
            dim=0,
        )
        for path, custom_group in groups_per_step:
            m2a, dpt, npt = calc_group_metrics_from_layer_tensor(layer_tensor, custom_group[layer_id])
            summaries[path]["m2a"] += m2a
            summaries[path]["dpt"] += dpt
            summaries[path]["npt"] += npt
            print(
                f"{os.path.basename(path)} layer={layer_id} m2a={m2a:.6f} dpt={dpt:.6f} npt={npt:.6f}",
                flush=True,
            )

    print("VERIFY_LOAD_SUMMARY_CSV", flush=True)
    print("step,file,avg_m2a,avg_dpt,avg_nodes_per_token", flush=True)
    for path, _ in groups_per_step:
        step = get_step_id(path)
        avg_m2a = summaries[path]["m2a"] / num_layers
        avg_dpt = summaries[path]["dpt"] / num_layers
        avg_npt = summaries[path]["npt"] / num_layers
        print(f"{step},{os.path.basename(path)},{avg_m2a:.9f},{avg_dpt:.9f},{avg_npt:.9f}", flush=True)


if args.groups:
    verify_groups_fast()
    raise SystemExit(0)


custom_group = torch.load(args.group)
num_layers = len(custom_group)
if args.layers is not None:
    num_layers = min(num_layers, args.layers)
eval_layer_ids = list(range(num_layers))


def calc_tokens_vectorized(groups, layer_id):
    num_devices = len(groups)
    num_experts = len(torch.tensor(groups).view(-1))
    expert_per_device = num_experts // num_devices
    calc_token_count = torch.zeros((num_devices,))
    groups = torch.tensor(groups).view(-1)
    groups_rev = torch.argsort(groups).view(-1)
    token_expert_cnt = torch.zeros((num_experts,), dtype=torch.float)
    comm_cnt_for_devices = torch.zeros((num_devices,), dtype=torch.float)
    num_tokens = 0
    num_ds = 0
    sum_nodes_per_token = 0.0
    for idx in sample_indices:
        temp = load_expert_counts(idx, layer_id)
        num_tokens += temp.shape[0]
        flat_temp = temp.flatten()
        mask = flat_temp != -1
        token_expert_cnt.index_add_(0, flat_temp[mask], torch.ones_like(flat_temp[mask], dtype=torch.float))
        devices_t = groups_rev[flat_temp[mask]]//expert_per_device
        calc_token_count.index_add_(0, devices_t, torch.ones_like(devices_t, dtype=torch.float))
        devices_t2 = torch.full(temp.shape, -1, dtype=torch.long)
        devices_t2.view(-1)[mask] = groups_rev[flat_temp[mask]] // expert_per_device
        sum_nodes_per_token += calc_avg_nodes_per_token(devices_t2, args.num_nodes, num_devices) * temp.shape[0]
        comp_idx = fully_vectorized_unique_rows(devices_t2)
        comm_cnt_for_devices.index_add_(0, comp_idx, torch.ones_like(comp_idx, dtype=torch.float))
        num_ds += comp_idx.shape[0]


    max_over_avg = calc_max_over_avg(calc_token_count)
    print(f"Tokens per group: {calc_token_count}, max/avg: {max_over_avg}, sum: {torch.sum(calc_token_count)}")

    avg_nodes_per_token = sum_nodes_per_token / num_tokens if num_tokens > 0 else 0.0
    return calc_token_count.tolist(), token_expert_cnt.tolist(), max_over_avg, num_ds/num_tokens, torch.max(comm_cnt_for_devices).item(), avg_nodes_per_token


sum_default_m2a = 0.0
sum_default_dpt = 0.0
sum_default_npt = 0.0
sum_custom_m2a = 0.0
sum_custom_dpt = 0.0
sum_custom_npt = 0.0
for layer_id in eval_layer_ids:
    print(f"Layer {layer_id}")
    layer_num_devices = len(custom_group[layer_id])
    layer_num_experts = len(torch.tensor(custom_group[layer_id]).view(-1))
    default_group = build_default_group(layer_num_experts, layer_num_devices)

    _, _, default_m2a, default_dpt, _, default_npt = calc_tokens_vectorized(default_group, layer_id)
    _, _, custom_m2a, custom_dpt, _, custom_npt = calc_tokens_vectorized(custom_group[layer_id], layer_id)
    print(f"num_devices (layer {layer_id}): {layer_num_devices}")
    print(f"Default m2a: {default_m2a}, dpt: {default_dpt}")
    print(f"Custom  m2a: {custom_m2a}, dpt: {custom_dpt}")
    print(f"Default avg nodes/token: {default_npt}")
    print(f"Custom  avg nodes/token: {custom_npt}")
    print("========================================")
    sum_default_m2a += default_m2a
    sum_default_dpt += default_dpt
    sum_default_npt += default_npt
    sum_custom_m2a += custom_m2a
    sum_custom_dpt += custom_dpt
    sum_custom_npt += custom_npt
print(f"num_layers from pt: {num_layers}")
print(f"Average default m2a across layers: {sum_default_m2a / num_layers}")
print(f"Average default dpt across layers: {sum_default_dpt / num_layers}")
print(f"Average custom  m2a across layers: {sum_custom_m2a / num_layers}")
print(f"Average custom  dpt across layers: {sum_custom_dpt / num_layers}")
print(f"Average default nodes/token across layers: {sum_default_npt / num_layers}")
print(f"Average custom  nodes/token across layers: {sum_custom_npt / num_layers}")
