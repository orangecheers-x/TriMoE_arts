import torch
import os
import json
import numpy as np
from collections import Counter
import random
import argparse


def cmp_list(list1, list2):
    return np.array_equal(np.array(list1), np.array(list2))

def fully_vectorized_unique_rows(tensor, pad_value=-1):

    N, K = tensor.shape
    device = tensor.device
    dtype = tensor.dtype
    
    sorted_tensor, _ = torch.sort(tensor, dim=1)
    
    unique_mask = torch.ones(N, K, dtype=torch.bool, device=device)
    unique_mask[:, 1:] = sorted_tensor[:, 1:] != sorted_tensor[:, :-1]
    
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

parser = argparse.ArgumentParser(description="Calculate group metrics")
parser.add_argument(
    "--name",
    type=str,
    help="Experiment name used in output file names",
    required=True
)
parser.add_argument(
    "--num_experts",
    type=int,
    required=True,
    help="Number of experts in the model"
)
parser.add_argument(
    "--devices",
    type=int,
    default=8,
    required=True
)
parser.add_argument(
    "--steps",
    type=int,
    required=True
)
parser.add_argument(
    "--layers",
    type=int,
    required=True
)
parser.add_argument(
    "--num_data",
    type=int,
    required=True
)
args = parser.parse_args()

torch.set_default_device("cuda:0")
input_path = f"../data/mergeds/{args.name}.pt"
start_group_file = f"../data/starts_up_groups/{args.name}_group_{args.devices}.pt"

pt = torch.load(input_path, mmap="cuda:0")


def load_expert_counts(num, layer_id):
    return pt[f"expert_dicts_{num}"][layer_id].to("cuda:0", dtype=torch.long)



num_experts = args.num_experts
num_devices = args.devices
expert_per_device = num_experts // num_devices
num_data = args.num_data

default_groups = [[x for x in range(group_id*expert_per_device, (group_id + 1) * expert_per_device)] for group_id in range(num_devices)]
def get_token_groups(expert_id, groups):
    for idx, group in enumerate(groups):
        if expert_id != -1 and expert_id in group:
            return idx
    return -1

def calc_max_over_avg(loads):
    avg_load = loads.mean()
    if avg_load <= 0:
        return float("inf")
    return (loads.max() / avg_load).item()


def calc_tokens_vectorized(groups, layer_id):
    calc_token_count = torch.zeros((num_devices,))
    groups = torch.tensor(groups).view(-1)
    groups_rev = torch.argsort(groups).view(-1)
    token_expert_cnt = torch.zeros((num_experts,), dtype=torch.float)
    comm_cnt_for_devices = torch.zeros((num_devices,), dtype=torch.float)
    num_tokens = 0
    num_ds = 0
    for idx in range(num_data):
        temp = load_expert_counts(idx, layer_id)
        num_tokens += temp.shape[0]
        mask = temp.flatten() != -1
        token_expert_cnt.index_add_(0, temp.flatten()[mask], torch.ones_like(temp.flatten()[mask], dtype=torch.float))
        devices_t = groups_rev[temp.flatten()[mask]]//expert_per_device
        calc_token_count.index_add_(0, devices_t, torch.ones_like(devices_t, dtype=torch.float))
        devices_t2 = groups_rev[temp.flatten()].reshape(temp.shape)//expert_per_device
        comp_idx = fully_vectorized_unique_rows(devices_t2)
        comm_cnt_for_devices.index_add_(0, comp_idx, torch.ones_like(comp_idx, dtype=torch.float))
        num_ds += comp_idx.shape[0]

    max_over_avg = calc_max_over_avg(calc_token_count)
    print(f"Tokens per group: {calc_token_count}, max/avg: {max_over_avg}")

    return calc_token_count.tolist(), token_expert_cnt.tolist(), max_over_avg, num_ds/num_tokens, torch.max(comm_cnt_for_devices).item()


random_group_8_t = list(range(num_experts))
random.shuffle(random_group_8_t)
random_group_8 = [random_group_8_t[i:i + num_experts// num_devices] for i in range(0, num_experts, num_experts// num_devices)]


def make_chunk_group(chunk_size):
    chunk_shuffle_group = []
    for i in range(num_experts//chunk_size):
        temp_group = list(range(i*chunk_size, (i+1)*chunk_size))
        random.shuffle(temp_group)
        chunk_shuffle_group += temp_group
    final_group = []
    for i in range(num_experts//num_devices):
        final_group.append(chunk_shuffle_group[i*expert_per_device:(i+1)*expert_per_device])
    return final_group

def sum_tokens(group, cnt_list):
    cnt = 0
    for expert_id in group:
        if expert_id != -1:
            cnt += cnt_list[expert_id]
    return cnt

def swap_two_expert(group1, group2, cnt_list):
    num_group1 = sum_tokens(group1, cnt_list)
    num_group2 = sum_tokens(group2, cnt_list)
    assert num_group1 >= num_group2
    sorted_group1 = sorted(group1, key=lambda x: cnt_list[x], reverse=True)
    sorted_group2 = sorted(group2, key=lambda x: cnt_list[x])
    preformed = False
    for t1 in range(len(group1)):
        for t2 in range(len(group2)):
            cnt_a = cnt_list[sorted_group1[t1]]
            cnt_b = cnt_list[sorted_group2[t2]]
            if cnt_a > cnt_b:
                if cnt_a - cnt_b <= (num_group1 - num_group2)//2:
                    sorted_group1[t1], sorted_group2[t2] = sorted_group2[t2], sorted_group1[t1]
                    preformed = True
                    break
        if preformed:
            break
        
    return sorted_group1, sorted_group2
    
    
def pair_two_group(group1, group2, cnt_list):
    assert sum_tokens(group1, cnt_list) >= sum_tokens(group2, cnt_list)
    
    ans_group1, ans_group2 = swap_two_expert(group1, group2, cnt_list)
    return ans_group1, ans_group2
    
def do_pair(groups, cnt_list, cnt_per_group):
    all_group_id = range(len(groups))
    all_group_id = sorted(all_group_id, key=lambda x: cnt_per_group[x], reverse=True)
    group1_id = all_group_id[0]
    group2_id = all_group_id[-1]
    group1 = groups[group1_id]
    group2 = groups[group2_id]
    print("Pair", group1_id, group2_id, cnt_per_group[group1_id], cnt_per_group[group2_id])
    new_group1, new_group2 = pair_two_group(group1, group2, cnt_list)
    groups[group1_id] = new_group1
    groups[group2_id] = new_group2
    return groups
    
    

num_steps = args.steps
num_layers = args.layers
os.makedirs(f'../data/groups/group_pairing_{args.name}_{num_devices}', exist_ok=True)


all_groups = [[] for _ in range(num_steps)]
for layer_id in range(num_layers):
    start_group = torch.load(start_group_file)[layer_id]
    groups = start_group.copy()
    for k in range(0, num_steps):
        print(groups)
        print(f"\n\nPair Group {k}")
        all_groups[k].append(groups.copy())
        device_cnt, expert_cnt, maxtoavg, dpt, mpt = calc_tokens_vectorized(groups, layer_id)
        groups = do_pair(groups, expert_cnt, device_cnt)
for k in range(num_steps):
    torch.save(all_groups[k], f'../data/groups/group_pairing_{args.name}_{num_devices}/group_pairing_{args.name}_{num_devices}_devices_steps_{k}.pt')
    
    
