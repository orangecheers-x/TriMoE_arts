import torch
import os
from models.qwen2_moe import Qwen2MoeForCausalLM
from models.qwen3_moe import Qwen3MoeForCausalLM
from config import Qwen3Config
from safetensors import safe_open
import argparse
from transformers import AutoTokenizer
import time

import loguru
import sys
import torch.distributed as dist
from utils import print_memory, get_rank, get_avg_num_tokens, calc_tokens, get_attention_times, comm_tokens, layer_times, get_avg_layer_times, moe_debug_times, get_avg_moe_debug_times, get_p95_average, clear_all_times
import random
import gc
import numpy as np
from moe_capture import finalize_capture, init_capture, set_current_request


parser = argparse.ArgumentParser()
parser.add_argument("--base_path", type=str, help="Base path for the model")
parser.add_argument("--bs", type=int, default=1, help="Batch size")
parser.add_argument("--layers", type=int, default=-1, help="Number of layers in the model")
parser.add_argument("--groups", type=str, default="default", help="Groups for expert placement, default is 'default'")
parser.add_argument("--groups_dir", type=str, default="default", help="Path to the expert placement file")
parser.add_argument("--base_group", type=str, default="none", help="Base group for expert placement, default is 'default'")
parser.add_argument("--data", type=str, default="default", help="Path to the input data file")
parser.add_argument("--num_of_runs", type=int, default=5, help="Number of runs")
parser.add_argument("--prompt_len", type=int, default=20000, help="Length of the prompt")
parser.add_argument("--length", type=int, default=20, help="Length of the generated text")
parser.add_argument("--max_tokens", type=int, default=500, help="Maximum number of tokens of porefill")
parser.add_argument("--topk_p", type=float, default=0.0, help="Top-k probability for expert pruning, default is 0.0 (no top-k)")
parser.add_argument("--prune_mode", type=str, default="prob", choices=["prob", "comm", "native"], help="Expert pruning mode")
parser.add_argument("--inter_node_cost", type=float, default=8.0, help="Relative communication cost for inter-node routing in comm pruning")
parser.add_argument("--repeat_tokens", type=int, default=-1)
parser.add_argument("--capture_dir", type=str, default="", help="Directory to store captured MoE selections and routing weights")
args = parser.parse_args()


random.seed(443)

assert not (args.groups != "default" and args.groups_dir != "default"), "Cannot specify both --groups and --groups_dir"

logger = loguru.logger

logger.remove()

config_path = os.path.join(args.base_path, "config.json")


local_rank = int(os.environ.get("LOCAL_RANK", 0))
logger.add(sys.stdout, level="ERROR", filter=lambda record: local_rank == 0, format="{message}")
device = torch.device(f"cuda:{local_rank}")
torch.cuda.set_device(local_rank)
torch.distributed.init_process_group(backend="nccl", init_method="env://", device_id=device)
logger.debug("world size", torch.distributed.get_world_size())
logger.debug("rank", torch.distributed.get_rank())
torch.set_default_dtype(torch.bfloat16)
torch.set_default_device(device)


rank = torch.distributed.get_rank()
world_size = torch.distributed.get_world_size()


vllm_config = Qwen3Config(config_path)
if args.layers != -1:
    vllm_config.model_config.hf_config.num_hidden_layers = args.layers




if args.groups != "default":
    groups_file = [args.groups]
elif args.groups_dir != "default":
    groups_file = sorted([os.path.join(args.groups_dir, f) for f in os.listdir(args.groups_dir) if f.endswith('.pt')],
                         key=lambda x: int(x.split('steps_')[1].split('.')[0]))
else:
    groups_file = ["default"]
def conversation_to_input_ids(messages):


    formatted_text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"


    for message in messages:
        role = "user"
        content = message
        formatted_text += f"<|im_start|>{role}\n{content}<|im_end|>\n"


    formatted_text += "<|im_start|>assistant\n"




    return formatted_text



def load_model_weights(model, checkpoint_dir):

    checkpoint_files = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.safetensors')],
                              key=lambda x: int(x.split('-')[1].split('.')[0]))


    for checkpoint_file in checkpoint_files:
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
        with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
            model.load_weights((name, checkpoint.get_tensor(name)) for name in checkpoint.keys())
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

def forward(input_ids, positions, is_prefill, model):
    global args
    dist.barrier()
    with torch.no_grad():
        for _ in range(1):
            output = model(input_ids=input_ids, positions=positions, is_prefill=is_prefill)
            dist.barrier()
    next_token = output[:, -1:, :]
    logits = model.get_output_logits(next_token)
    predicted_token_ids = model.sample(logits)



    predicted_token_ids = torch.tensor(predicted_token_ids).to(device)
    return predicted_token_ids


def read_expert_placement(file_path):
    pt = torch.tensor(torch.load(file_path, map_location='cpu')).view(-1, vllm_config.model_config.hf_config.num_experts)
    logger.debug(pt.shape)
    return pt





if args.data != "default":
    data_seq_len = args.prompt_len
    inputs = open(args.data, "r").readlines()


    inputs = list(map(lambda x: (x*(data_seq_len//len(x) + 1))[:data_seq_len], inputs))
    for i in inputs:
        assert len(i) == data_seq_len, f"Input length {len(i)} is not equal to {data_seq_len}"
else:
    inputs = ["23岁还没住过亚朵怎么办"] * args.bs * world_size * args.num_of_runs

generate_length = args.length
num_of_runs = args.num_of_runs

def get_input(idx_runs, tokenizer):
    input_texts = []
    for i in range(idx_runs*args.bs*world_size, (idx_runs+1)*args.bs*world_size, args.bs):
        input_texts.append(list(map(lambda x: [x], inputs[i:i+args.bs])))
    input_text = input_texts[rank]

    logger.debug(f"{idx_runs}, {rank}, {input_text[:1][:50]}, {len(input_text)}")
    input_text = list(map(lambda x: conversation_to_input_ids(x), input_text))
    logger.debug(f"{input_text}, {list(map(len, input_text))}")
    input_ids = tokenizer(input_text, return_tensors="pt", padding=True).input_ids
    if args.max_tokens != -1:
        if args.repeat_tokens != -1:
            input_ids = input_ids[:, :args.repeat_tokens]
            input_ids = input_ids.repeat(1, args.max_tokens // args.repeat_tokens + 1)
        input_ids = input_ids[:, :args.max_tokens]

    input_ids = input_ids.to(device)
    return input_ids

def single_run(idx_runs, tokenizer, model):
    print_memory(f"Run {idx_runs+1}/{num_of_runs}")
    input_ids = get_input(idx_runs, tokenizer)

    position = torch.cat([torch.arange(input_ids.shape[-1], device=device)]*args.bs).to(device)
    position_cnt = input_ids.shape[-1]


    result = [""]*args.bs

    dist.barrier()
    torch.cuda.synchronize()
    st_time = time.time_ns()
    if args.capture_dir:
        assert args.bs == 1, "capture_dir mode requires bs=1"
        set_current_request(idx_runs * world_size + rank)

    logger.info("Prefill:")
    torch.cuda.nvtx.range_push("prefill")
    ans = forward(input_ids, position, is_prefill=True, model=model)
    dist.barrier()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    ed_time = time.time_ns()

    next_token = tokenizer.batch_decode(ans, skip_special_tokens=True)
    result = list(map(lambda x: x[1] + next_token[x[0]], enumerate(result)))

    torch.cuda.synchronize()
    dt_per_token = []
    for i in range(generate_length):
        logger.info(f"Token {i}")
        input_ids = ans
        position = torch.tensor([[position_cnt+i]]*args.bs).to(device)

        torch.cuda.synchronize()
        temp_time_st = time.time_ns()
        ans = forward(input_ids, position, is_prefill=False, model=model)
        torch.cuda.synchronize()
        temp_time = time.time_ns()

        dt_per_token.append((temp_time - temp_time_st) / 1_000_000)
        next_token = tokenizer.batch_decode(ans, skip_special_tokens=True)
        logger.success(f"ans: {next_token}")
        result = list(map(lambda x: x[1] + next_token[x[0]], enumerate(result)))
    torch.cuda.synchronize()

    avg_decode_time = get_p95_average(dt_per_token)
    prefill_time = (ed_time - st_time) / 1_000_000
    return prefill_time, avg_decode_time


def run_group(group_file_path):
    clear_all_times()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    logger.info(f"group_file_path: {group_file_path}")
    prefill_times = []
    decode_times = []
    comm_dpts = []
    node_dpts = []
    if group_file_path == "default":
        default_placement = list(range(vllm_config.model_config.hf_config.num_experts))
        groups = torch.tensor(default_placement * vllm_config.model_config.hf_config.num_hidden_layers).view(-1, vllm_config.model_config.hf_config.num_experts)
    else:
        groups = read_expert_placement(group_file_path)
    if args.base_group == "none":
        base_group = None
    elif args.base_group == "default":
        default_placement = list(range(vllm_config.model_config.hf_config.num_experts))
        base_group = torch.tensor(default_placement * vllm_config.model_config.hf_config.num_hidden_layers).view(-1, vllm_config.model_config.hf_config.num_experts)
    else:
        base_group = read_expert_placement(args.base_group)

    torch.set_default_device("cpu")
    groups = groups.to("cpu")
    base_group = base_group.to("cpu")
    model = Qwen3MoeForCausalLM(vllm_config=vllm_config, groups=groups, base_group=base_group, topk_p=args.topk_p, prune_mode=args.prune_mode, inter_node_cost=args.inter_node_cost)
    torch.set_default_device(device)
    model.eval()
    if args.capture_dir:
        init_capture(args.capture_dir, rank)
        for layer_idx, layer in enumerate(model.model.layers):
            layer.mlp.experts.capture_enabled = True
            layer.mlp.experts.layer_idx = layer_idx
    tokenizer = AutoTokenizer.from_pretrained(args.base_path, trust_remote_code=True)
    checkpoint_dir = args.base_path
    load_model_weights(model, checkpoint_dir)
    model = model.to(device)
    model.move_moe_to_device(device)


    torch.cuda.synchronize()
    print_memory("after moving model to device")


    for idx_runs in range(num_of_runs):
        comm_start = len(comm_tokens)
        prefill_time, decode_time = single_run(idx_runs, tokenizer, model)

        print_memory(f"Run {idx_runs+1}/{num_of_runs} finished")
        prefill_times.append(prefill_time)
        decode_times.append(decode_time)
        run_comm = comm_tokens[comm_start:]
        if run_comm:
            comm_dpts.append(sum(x[0] for x in run_comm) / len(run_comm))
            node_dpts.append(sum(x[7] for x in run_comm) / len(run_comm))
    if args.capture_dir:
        finalize_capture()
    return prefill_times, decode_times, comm_dpts, node_dpts

def make_debug_data(prefill_times, decode_times, comm_dpts, node_dpts):
    prefill_time = torch.tensor([get_p95_average(prefill_times)], device=device, dtype=torch.float32)
    decode_time = torch.tensor([get_p95_average(decode_times)], device=device, dtype=torch.float32)

    num_comm = torch.tensor([get_p95_average(comm_dpts)], device=device, dtype=torch.float32)
    num_nodes = torch.tensor([get_p95_average(node_dpts)], device=device, dtype=torch.float32)
    torch.distributed.all_reduce(prefill_time, op=dist.ReduceOp.AVG)
    torch.distributed.all_reduce(num_comm, op=dist.ReduceOp.AVG)
    torch.distributed.all_reduce(num_nodes, op=dist.ReduceOp.AVG)
    max_calc_tokens = torch.tensor(calc_tokens, device=device, dtype=torch.float32)
    min_calc_tokens = torch.tensor(calc_tokens, device=device, dtype=torch.float32)
    torch.distributed.all_reduce(max_calc_tokens, op=dist.ReduceOp.MAX)
    torch.distributed.all_reduce(min_calc_tokens, op=dist.ReduceOp.MIN)
    min_calc_tokens[min_calc_tokens == 0] = 1
    max_to_mins = (max_calc_tokens / min_calc_tokens)

    avg_moe_debug = get_avg_moe_debug_times()

    return {
        "prefill_time": prefill_time.item(),
        "moe_forward_time": avg_moe_debug[0],
        "decode_time": decode_time.item(),
        "all2all2": avg_moe_debug[12],
        "max_calc_tokens": max_calc_tokens.mean().item(),
        "max_to_mins": max_to_mins.mean().item(),
        "comm_dpt": num_comm.item(),
        "node_dpt": num_nodes.item(),
        "comp_and_barrier": avg_moe_debug[16],
    }


def make_groups_data(pt_results):

    T = torch.stack([
        torch.tensor([x["prefill_time"] for x in pt_results],          dtype=torch.float32, device=device),
        torch.tensor([x["moe_forward_time"] for x in pt_results],          dtype=torch.float32, device=device),
        torch.tensor([x["decode_time"] for x in pt_results],              dtype=torch.float32, device=device),
        torch.tensor([x["all2all2"] for x in pt_results],              dtype=torch.float32, device=device),
        torch.tensor([x["comp_and_barrier"] for x in pt_results],          dtype=torch.float32, device=device),
        torch.tensor([x["max_calc_tokens"] for x in pt_results], dtype=torch.float32, device=device),
        torch.tensor([x["max_to_mins"] for x in pt_results], dtype=torch.float32, device=device),
        torch.tensor([x["comm_dpt"] for x in pt_results], dtype=torch.float32, device=device),
        torch.tensor([x["node_dpt"] for x in pt_results], dtype=torch.float32, device=device),
    ], dim=0)

    dist.all_reduce(T, op=dist.ReduceOp.SUM)

    T = T / dist.get_world_size()
    avg_ttft, _, avg_tbt, _, _, _, avg_max_to_mins, avg_comm_dpt, avg_node_dpt = [
        T[i].tolist() for i in range(9)
    ]
    if dist.get_rank() == 0:
        logger.error(f"TTFT: {avg_ttft}")
        logger.error(f"TBT: {avg_tbt}")
        logger.error(f"Max to Mins: {avg_max_to_mins}")
        logger.error(f"Comm DPT: {avg_comm_dpt}")
        logger.error(f"Node DPT: {avg_node_dpt}")

def main():
    pt_results = []
    for group_file_path in groups_file:
        prefill_times, decode_times, comm_dpts, node_dpts = run_group(group_file_path)
        pt_results.append(make_debug_data(prefill_times, decode_times, comm_dpts, node_dpts))
    make_groups_data(pt_results)

main()

dist.destroy_process_group()
