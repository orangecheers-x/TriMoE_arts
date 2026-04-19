import torch
from tqdm import tqdm
import argparse



parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str)
parser.add_argument("--num_layer", type=int)
parser.add_argument("--output", type=str)
parser.add_argument("--num_device", type=int, default=4)
args = parser.parse_args()

num_layer = args.num_layer
num_device = args.num_device

layer_groups = [[] for _ in range(num_device)]
current_groups = [[] for _ in range(num_device)]
def export_selections(line):

        parts = line.split("[")[1].split("]")[0]
        if "in" in parts:
            print("?", line)
        return eval("[" + parts + "]")



with open(args.input, "r") as file:
    for line in tqdm(file):
        for rank in range(num_device):
            if f"Rank {rank}" not in line:
                continue
            if not line.startswith("MOE,"):
                continue
            if ("MOE: Layer") in line:
                if current_groups[rank]:
                    layer_groups[rank].append(current_groups[rank])
                    current_groups[rank] = []
            else:
                current_groups[rank].append(line)


for rank in range(num_device):
    if current_groups[rank]:
        layer_groups[rank].append(current_groups[rank])

print(len(layer_groups[0]))

selections = {}


for rank in range(num_device):
    for i in range(0, len(layer_groups[rank]), num_layer):
        layer_group = layer_groups[rank][i:i + num_layer]
        if len(layer_group) != num_layer:
            continue
        request_id = i // num_layer * num_device + rank
        selections[f"expert_dicts_{request_id}"] = {}
        for idx, layer in enumerate(layer_group):
            selections[f"expert_dicts_{request_id}"][idx] = torch.tensor([export_selections(line) for line in layer], dtype=torch.int32)
        print(selections[f"expert_dicts_{request_id}"][0].shape)


torch.save(selections, args.output)