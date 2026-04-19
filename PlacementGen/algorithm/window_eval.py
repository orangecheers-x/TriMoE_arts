import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a fixed grouping on the full dataset with sliding windows."
    )
    parser.add_argument("--group", type=str, required=True, help="Path to grouping .pt file")
    parser.add_argument("--data", type=str, required=True, help="Path to merged routing .pt file")
    parser.add_argument(
        "--window_size",
        type=int,
        default=500,
        help="Number of samples in each evaluation window",
    )
    parser.add_argument(
        "--num_data",
        type=int,
        default=None,
        help="Optional limit on number of samples to evaluate; default uses all expert_dicts_* samples",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Optional output directory; default is algorithm/plots/<group_stem>_window_eval",
    )
    return parser.parse_args()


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


def load_expert_counts(sample, layer_id):
    if isinstance(sample, dict):
        layer_key = f"layer_{layer_id}"
        if layer_key in sample:
            return sample[layer_key].cpu()
        if layer_id in sample:
            return sample[layer_id].cpu()
        layer_id_str = str(layer_id)
        if layer_id_str in sample:
            return sample[layer_id_str].cpu()
        raise KeyError(f"Layer {layer_id} not found in sample")
    return sample[layer_id].cpu()


def build_expert_to_device(groups):
    flat_groups = [expert for group in groups for expert in group]
    num_experts = len(flat_groups)
    mapping = torch.empty(num_experts, dtype=torch.long)
    for device_id, group in enumerate(groups):
        mapping[torch.tensor(group, dtype=torch.long)] = device_id
    return mapping


def count_unique_devices_per_token(devices_per_token):
    sorted_devices, _ = torch.sort(devices_per_token, dim=1)
    valid = sorted_devices != -1
    first_unique = torch.ones_like(sorted_devices, dtype=torch.bool)
    first_unique[:, 1:] = sorted_devices[:, 1:] != sorted_devices[:, :-1]
    return (valid & first_unique).sum(dim=1)


def plot_metrics(window_labels, avg_dpt, avg_m2a, out_path, title):
    x = list(range(len(window_labels)))

    fig, ax_left = plt.subplots(figsize=(11, 5), dpi=150)
    ax_right = ax_left.twinx()

    line_dpt = ax_left.plot(
        x,
        avg_dpt,
        color="#1f77b4",
        marker="o",
        linewidth=2,
        label="Communication (avg dpt)",
    )
    line_m2a = ax_right.plot(
        x,
        avg_m2a,
        color="#ff7f0e",
        marker="s",
        linewidth=2,
        label="Load balance (avg m2a)",
    )

    ax_left.set_xlabel("Sample window")
    ax_left.set_ylabel("Average communication (dpt)", color="#1f77b4")
    ax_right.set_ylabel("Average load balance (m2a)", color="#ff7f0e")
    ax_left.set_title(title)
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(window_labels, rotation=45, ha="right")
    ax_left.grid(True, alpha=0.3)

    lines = line_dpt + line_m2a
    labels = [line.get_label() for line in lines]
    ax_left.legend(lines, labels, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()

    group_path = Path(args.group).resolve()
    data_path = Path(args.data).resolve()
    group_stem = group_path.stem
    data_stem = data_path.stem

    if args.out_dir is None:
        out_dir = Path(__file__).resolve().parent / "plots" / f"{group_stem}_window_eval"
    else:
        out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {data_path}")
    pt = torch.load(data_path, map_location="cpu", mmap=True)
    custom_group = torch.load(group_path)

    sample_indices = get_sample_indices_from_pt(pt)
    if args.num_data is not None:
        sample_indices = sample_indices[: args.num_data]
    if not sample_indices:
        raise ValueError("No expert_dicts_* keys found in data pt")

    num_layers = len(custom_group)
    num_samples = len(sample_indices)
    num_windows = math.ceil(num_samples / args.window_size)

    expert_to_device = [build_expert_to_device(groups) for groups in custom_group]
    num_devices_per_layer = [len(groups) for groups in custom_group]

    device_loads = [
        torch.zeros((num_windows, num_devices_per_layer[layer_id]), dtype=torch.float64)
        for layer_id in range(num_layers)
    ]
    unique_devices_sum = torch.zeros((num_windows, num_layers), dtype=torch.float64)
    token_counts = torch.zeros((num_windows, num_layers), dtype=torch.float64)

    progress = tqdm(
        enumerate(sample_indices),
        total=num_samples,
        desc="Evaluating windows",
    )
    for position, sample_idx in progress:
        window_id = position // args.window_size
        sample = pt[f"expert_dicts_{sample_idx}"]

        for layer_id in range(num_layers):
            layer_tensor = load_expert_counts(sample, layer_id)
            if layer_tensor.numel() == 0:
                continue

            layer_tensor = layer_tensor.long()
            valid_mask = layer_tensor != -1
            mapping = expert_to_device[layer_id]

            if valid_mask.any():
                valid_experts = layer_tensor[valid_mask]
                devices = mapping[valid_experts]
                device_hist = torch.bincount(
                    devices,
                    minlength=num_devices_per_layer[layer_id],
                ).to(torch.float64)
                device_loads[layer_id][window_id] += device_hist

            devices_per_token = torch.full_like(layer_tensor, -1, dtype=torch.long)
            if valid_mask.any():
                devices_per_token[valid_mask] = mapping[layer_tensor[valid_mask]]

            unique_devices = count_unique_devices_per_token(devices_per_token)
            unique_devices_sum[window_id, layer_id] += unique_devices.sum().item()
            token_counts[window_id, layer_id] += layer_tensor.shape[0]

    per_window_avg_dpt = []
    per_window_avg_m2a = []
    csv_rows = []
    window_labels = []

    for window_id in range(num_windows):
        start_pos = window_id * args.window_size
        end_pos = min((window_id + 1) * args.window_size, num_samples)
        start_sample = sample_indices[start_pos]
        end_sample = sample_indices[end_pos - 1]

        layer_dpts = []
        layer_m2as = []
        for layer_id in range(num_layers):
            tokens = token_counts[window_id, layer_id].item()
            if tokens == 0:
                continue

            dpt = unique_devices_sum[window_id, layer_id].item() / tokens
            loads = device_loads[layer_id][window_id]
            if loads.mean() <= 0:
                continue
            m2a = (loads.max() / loads.mean()).item()

            layer_dpts.append(dpt)
            layer_m2as.append(m2a)

        if not layer_dpts or not layer_m2as:
            continue

        avg_dpt = sum(layer_dpts) / len(layer_dpts)
        avg_m2a = sum(layer_m2as) / len(layer_m2as)

        label = f"{start_sample}-{end_sample}"
        window_labels.append(label)
        per_window_avg_dpt.append(avg_dpt)
        per_window_avg_m2a.append(avg_m2a)
        csv_rows.append(
            {
                "window_id": window_id,
                "start_sample": start_sample,
                "end_sample": end_sample,
                "num_samples": end_pos - start_pos,
                "avg_dpt": avg_dpt,
                "avg_m2a": avg_m2a,
            }
        )

    csv_path = out_dir / f"{group_stem}_window_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "window_id",
                "start_sample",
                "end_sample",
                "num_samples",
                "avg_dpt",
                "avg_m2a",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    plot_path = out_dir / f"{group_stem}_window_metrics.png"
    title = f"{group_stem} on {data_stem} (window={args.window_size})"
    plot_metrics(window_labels, per_window_avg_dpt, per_window_avg_m2a, plot_path, title)

    metrics_path = out_dir / f"{group_stem}_window_metrics.pt"
    torch.save(
        {
            "group": str(group_path),
            "data": str(data_path),
            "window_size": args.window_size,
            "window_labels": window_labels,
            "avg_dpt": per_window_avg_dpt,
            "avg_m2a": per_window_avg_m2a,
            "rows": csv_rows,
        },
        metrics_path,
    )

    print(f"Saved CSV: {csv_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved raw metrics: {metrics_path}")


if __name__ == "__main__":
    main()
