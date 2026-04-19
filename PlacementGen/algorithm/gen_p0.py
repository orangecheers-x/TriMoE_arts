import torch
import networkx as nx
import heapq
import argparse

parser = argparse.ArgumentParser(description="Expert Group Partitioning")
parser.add_argument('--name', type=str, required=True)
parser.add_argument('--num_devices', type=int, required=True,
                    help="Number of device groups, e.g. 16")
parser.add_argument('--num_nodes', type=int, default=1,
                    help="Number of physical nodes, e.g. 2")
parser.add_argument('--layers', type=int, required=True)
args = parser.parse_args()


def load_probmatrix():
    result = torch.load(
        f"../data/cal_experts/{args.name}_cal_expert.pt",
        map_location="cpu",
        mmap=True,
    )
    return result


def build_layer_graphs(layer_data):
    layer_graph = nx.Graph()
    n = layer_data.shape[0]
    for i in range(n):
        layer_graph.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(layer_data[i][j])
            if w != 0:
                layer_graph.add_edge(i, j, weight=w)
    return layer_graph


def weighted_degree(G, v):
    return sum(d["weight"] for _, _, d in G.edges(v, data=True))


def greedy_partition_graph(G: nx.Graph, k: int):
    nodes = list(G.nodes)
    n = len(nodes)
    if n == 0:
        return [[] for _ in range(k)]
    if k > n:
        raise ValueError(f"k={k} is larger than number of nodes={n}")

    degree = {v: weighted_degree(G, v) for v in nodes}
    seeds = sorted(nodes, key=lambda x: degree[x], reverse=True)[:k]

    groups = [[s] for s in seeds]
    heaps = [[] for _ in range(k)]
    assigned = set(seeds)

    base = n // k
    extras = n % k
    limits = [base + 1 if i < extras else base for i in range(k)]

    def push_neighbors(gid, v):
        for u, edge_attr in G[v].items():
            if u in assigned:
                continue
            heapq.heappush(heaps[gid], (-edge_attr["weight"], u))

    for gid, s in enumerate(seeds):
        push_neighbors(gid, s)

    remaining = n - k
    gid = 0

    while remaining > 0:
        if len(groups[gid]) >= limits[gid]:
            gid = (gid + 1) % k
            continue

        while heaps[gid] and heaps[gid][0][1] in assigned:
            heapq.heappop(heaps[gid])

        if heaps[gid]:
            _, v = heapq.heappop(heaps[gid])
        else:
            v = next(u for u in nodes if u not in assigned)

        groups[gid].append(v)
        assigned.add(v)
        remaining -= 1
        push_neighbors(gid, v)

        gid = (gid + 1) % k

    return [sorted(grp) for grp in groups]


def build_group_coarse_graph(original_graph: nx.Graph, expert_groups):
    coarse_graph = nx.Graph()
    num_groups = len(expert_groups)

    for gid in range(num_groups):
        coarse_graph.add_node(gid)

    expert_to_group = {}
    for gid, group in enumerate(expert_groups):
        for expert in group:
            expert_to_group[expert] = gid

    edge_accum = {}
    for u, v, data in original_graph.edges(data=True):
        gu = expert_to_group[u]
        gv = expert_to_group[v]
        if gu == gv:
            continue
        a, b = sorted((gu, gv))
        edge_accum[(a, b)] = edge_accum.get((a, b), 0.0) + float(data["weight"])

    for (a, b), w in edge_accum.items():
        coarse_graph.add_edge(a, b, weight=w)

    return coarse_graph


def reorder_groups_by_node(original_graph: nx.Graph, expert_groups, num_nodes: int):
    if num_nodes <= 1:
        return expert_groups

    num_groups = len(expert_groups)
    if num_groups % num_nodes != 0:
        raise ValueError(
            f"num_devices={num_groups} must be divisible by num_nodes={num_nodes}"
        )

    coarse_graph = build_group_coarse_graph(original_graph, expert_groups)

    node_group_ids = greedy_partition_graph(coarse_graph, num_nodes)

    reordered_groups = []
    for node_id in range(num_nodes):
        gids = sorted(node_group_ids[node_id])
        for gid in gids:
            reordered_groups.append(expert_groups[gid])

    return reordered_groups


def main():
    result = load_probmatrix()
    all_partition = []

    for i in range(args.layers):
        layer_key = f"layer_{i}"
        if layer_key in result:
            layer_data = result[layer_key]
            prob_matrix = layer_data['prob_matrix']
            layer_graph = build_layer_graphs(prob_matrix)

            partition = greedy_partition_graph(layer_graph, k=args.num_devices)

            partition = reorder_groups_by_node(
                original_graph=layer_graph,
                expert_groups=partition,
                num_nodes=args.num_nodes
            )

            all_partition.append(partition)
        else:
            print(f"Layer {layer_key} not found in the result.")

    return all_partition


if __name__ == "__main__":
    all_partition = main()
    print(len(all_partition))
    print(all_partition)
    torch.save(
        all_partition,
        f'../data/starts_up_groups/{args.name}_group_{args.num_devices}.pt'
    )
