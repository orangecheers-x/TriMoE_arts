import torch
import os
import json
import numpy as np
from typing import List

from utils import get_rank

def prune_experts(
        expert_ids, probs,
        *,
        dev_prob_thresh = 0.05,
        num_devices     = 8,
        expert_per_device = 16):
    """
    返回保持顺序的 (keep_ids, keep_probs)
    """

    if expert_ids.dim() == 2:
        outs_id, outs_p = [], []
        for ids, ps in zip(expert_ids, probs):
            pid, pp = prune_experts(
                ids, ps,
                dev_prob_thresh=dev_prob_thresh,
                num_devices=num_devices,
                expert_per_device=expert_per_device,
            )
            outs_id.append(pid)
            outs_p.append(pp)
        return torch.stack(outs_id, 0), torch.stack(outs_p, 0)


    assert expert_ids.dim() == 1

    buckets = {d: [] for d in range(num_devices)}
    for eid, p in zip(expert_ids.tolist(), probs.tolist()):
        buckets[eid // expert_per_device].append((eid, p))


    gpu_drop = []
    for dev, lst in buckets.items():
        total_prob = sum(p for _, p in lst)
        gpu_drop.append((dev, total_prob, [eid for eid, _ in lst]))


    gpu_drop.sort(key=lambda x: x[1])

    drop_ids       = set()
    dropped_prob   = 0.0
    prob_budget    = dev_prob_thresh

    for _, total_prob, eids in gpu_drop:
        if dropped_prob + total_prob <= prob_budget:
            drop_ids.update(eids)
            dropped_prob += total_prob


    if dropped_prob < prob_budget:
        remaining = [(eid, p) for eid, p in zip(expert_ids.tolist(), probs.tolist())
                     if eid not in drop_ids]
        remaining.sort(key=lambda x: x[1])

        for eid, p in remaining:
            if dropped_prob + p <= prob_budget:
                drop_ids.add(eid)
                dropped_prob += p
            else:
                break


    new_ids = torch.where(
        torch.tensor([eid in drop_ids for eid in expert_ids.tolist()]),
        torch.full_like(expert_ids, -1),
        expert_ids
    )
    new_probs = torch.where(
        new_ids == -1,
        torch.zeros_like(probs),
        probs
    )

    return new_ids, new_probs

import torch



def prune_experts_batch(
    expert_ids: torch.Tensor,
    probs: torch.Tensor,
    group: torch.Tensor,
    group_rev: torch.Tensor,
    base_group: torch.Tensor,
    base_group_rev: torch.Tensor,
    *,
    dev_prob_thresh: float = 0.05,
    num_devices: int = 8,
    expert_per_device: int = 16,
    prune_mode: str = "prob",
    inter_node_cost: float = 8.0,
):
    if base_group is None:
        base_fz = expert_ids
    else:
        origin_fz = group[expert_ids]
        base_fz = base_group_rev[origin_fz]

    B, _ = base_fz.shape
    device = base_fz.device
    if prune_mode == "native":
        sorted_prob, sorted_idx = torch.sort(probs, dim=-1)
        dropped_cumsum = torch.cumsum(sorted_prob, dim=-1)
        keep_individual_mask_sorted = dropped_cumsum > dev_prob_thresh
        keep_individual_mask = torch.zeros_like(
            keep_individual_mask_sorted,
            dtype=torch.bool,
            device=device,
        )
        keep_individual_mask.scatter_(1, sorted_idx, keep_individual_mask_sorted)
    else:
        dev_id = base_fz // expert_per_device
        dev_prob = torch.zeros(B, num_devices, device=device, dtype=probs.dtype)
        dev_prob.scatter_add_(1, dev_id, probs)

        if prune_mode == "comm":
            gpus_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", max(1, min(num_devices, torch.cuda.device_count()))))
            src_rank = get_rank()
            dev_ids = torch.arange(num_devices, device=device)
            src_node = src_rank // gpus_per_node
            dst_nodes = dev_ids // gpus_per_node
            same_device = dev_ids == src_rank
            same_node = dst_nodes == src_node
            dev_cost = torch.full((num_devices,), float(inter_node_cost), device=device, dtype=probs.dtype)
            dev_cost = torch.where(same_node, torch.ones_like(dev_cost), dev_cost)
            dev_cost = torch.where(same_device, torch.full_like(dev_cost, 1e-6), dev_cost)
            score = dev_prob / dev_cost.unsqueeze(0)
            score = torch.where(dev_prob > 0, score, torch.full_like(score, -torch.inf))
            sorted_dev = torch.argsort(score, dim=-1, descending=True)
            sorted_prob = dev_prob.gather(1, sorted_dev)
            target_budget = torch.clamp(probs.sum(dim=-1, keepdim=True) - dev_prob_thresh, min=0.)
            prev_cumsum = torch.cumsum(sorted_prob, dim=-1) - sorted_prob
            keep_gpu_mask_sorted = (sorted_prob > 0) & (prev_cumsum < target_budget)
            keep_gpu_mask = torch.zeros_like(keep_gpu_mask_sorted)
            keep_gpu_mask.scatter_(1, sorted_dev, keep_gpu_mask_sorted)
        elif prune_mode == "prob":
            sorted_prob, sorted_dev = torch.sort(dev_prob, dim=-1)
            cumsum_prob = torch.cumsum(sorted_prob, dim=-1)
            keep_gpu_mask_sorted = cumsum_prob > dev_prob_thresh
            keep_gpu_mask = torch.zeros_like(keep_gpu_mask_sorted)
            keep_gpu_mask.scatter_(1, sorted_dev, keep_gpu_mask_sorted)
        else:
            raise ValueError(f"Unsupported prune_mode: {prune_mode}")

        drop_mask = (~keep_gpu_mask).gather(1, dev_id)
        keep_individual_mask = ~drop_mask

    if base_group is not None:
        base_fz = base_group[base_fz]
        base_fz = group_rev[base_fz]

    keep_ids = torch.where(keep_individual_mask, base_fz, torch.full_like(base_fz, -1))
    keep_probs = torch.where(keep_individual_mask, probs, torch.zeros_like(probs))
    return keep_ids, keep_probs
