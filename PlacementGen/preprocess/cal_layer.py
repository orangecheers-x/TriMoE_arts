import torch
from collections import defaultdict
import argparse
from tqdm import tqdm


parser = argparse.ArgumentParser(description="Expert Group Partitioning")
parser.add_argument('--name', type=str, required=True)
parser.add_argument('--num_data', type=int, required=True)
parser.add_argument('--num_experts', type=int, required=True)
parser.add_argument('--start_idx', type=int, default=0)
args = parser.parse_args()
num_experts = args.num_experts
DEFAULT_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.set_default_device(DEFAULT_DEVICE)

def batched_self_cartesian_add_no_diag(vec2d: torch.Tensor, mat: torch.Tensor):
    device = mat.device
    vec2d = vec2d.to(device).long()
    N, L = vec2d.shape

    r = vec2d.unsqueeze(-1).expand(N, L, L)
    c = vec2d.unsqueeze(1).expand(N, L, L)

    mask = r != c
    r = r[mask]
    c = c[mask]

    mat.index_put_((r, c), torch.ones_like(r, dtype=mat.dtype), accumulate=True)
    return mat


def analyze_expert_coactivation_by_layer(pt_path, data_num, max_num=1):
    pt = torch.load(pt_path, map_location=DEFAULT_DEVICE)

    layer_stats = defaultdict(lambda: {
        'count_ij': torch.zeros((num_experts+1, num_experts+1), dtype=torch.long),
        'count_i': torch.zeros(num_experts+1, dtype=torch.long)
    })

    for num in tqdm(range(data_num, data_num + max_num)):
        key = f"expert_dicts_{num}"
        if key not in pt:
            continue

        for layer_id, layer_data in pt[key].items():
            experts_matrix = layer_data.to(DEFAULT_DEVICE).long()
            layer_key = f"layer_{layer_id}"
            experts_matrix[experts_matrix < 0] = num_experts

            batched_self_cartesian_add_no_diag(experts_matrix, layer_stats[layer_key]['count_ij'])
            layer_stats[layer_key]["count_i"].index_add_(0, experts_matrix.flatten(), torch.ones_like(experts_matrix.flatten(), dtype=torch.long))


    for key in layer_stats:
        layer_stats[key]['count_ij'] = layer_stats[key]['count_ij'][:num_experts, :num_experts]
        layer_stats[key]['count_i'] = layer_stats[key]['count_i'][:num_experts]

    result = {}
    for layer_key in layer_stats:
        prob_matrix = torch.zeros((num_experts, num_experts), dtype=torch.float32)
        count_i = layer_stats[layer_key]['count_i']
        count_ij = layer_stats[layer_key]['count_ij']
        
        for i in range(num_experts):
            if count_i[i] > 0:
                prob_matrix[i] = count_ij[i].float() / count_i[i]
        
        flat_probs = prob_matrix.flatten()
        top_values, top_indices = torch.topk(flat_probs, 32)
        print("prob matrix")
        result[layer_key] = {
            'prob_matrix': prob_matrix,
            'top_pairs': [(int(idx//num_experts), int(idx%num_experts), float(val)) 
                         for val, idx in zip(top_values.tolist(), top_indices.tolist())]
        }

    torch.save(result, f"../data/cal_experts/{args.name}_cal_expert.pt")
    return result

if __name__ == "__main__":
    layer_results = analyze_expert_coactivation_by_layer(
        pt_path=f"../data/mergeds/{args.name}.pt",
        data_num=args.start_idx,
        max_num=args.num_data,
    )
    
    for layer_id in sorted(layer_results.keys(), key=lambda x: int(x.split('_')[1])):
        print(f"\n{layer_id} Top co-activated pairs:")
        for i, (expert_i, expert_j, prob) in enumerate(layer_results[layer_id]['top_pairs'][:5]):
            print(f"Rank {i+1}: Expert {expert_i} → {expert_j} ({prob:.4f})")
