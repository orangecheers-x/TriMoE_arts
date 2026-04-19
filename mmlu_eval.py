from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

CHOICES = ["A", "B", "C", "D"]


@dataclass
class MMLUExample:
    subject: str
    question: str
    options: List[str]
    answer: str
    prompt: str


parser = argparse.ArgumentParser()
parser.add_argument("--base_path", type=str, required=True, help="Model directory")
parser.add_argument("--mmlu_dir", type=str, required=True, help="MMLU root containing dev/ and test/ or val/")
parser.add_argument("--split", type=str, default="test", choices=["test", "val", "validation"], help="Evaluation split")
parser.add_argument("--subjects", type=str, default="all", help="Comma-separated subject names, or all")
parser.add_argument("--shots", type=int, default=5, help="Few-shot examples per subject")
parser.add_argument("--bs", type=int, default=1, help="Local question batch size per rank")
parser.add_argument("--limit", type=int, default=-1, help="Max questions per subject")
parser.add_argument("--layers", type=int, default=-1, help="Number of model layers to keep")
parser.add_argument("--groups", type=str, default="default", help="Single placement file, or default")
parser.add_argument("--groups_dir", type=str, default="default", help="Directory of placement files")
parser.add_argument("--base_group", type=str, default="default", help="Base placement file, default, or none")
parser.add_argument("--topk_p", type=float, default=0.0, help="Expert pruning probability")
parser.add_argument("--prune_mode", type=str, default="prob", choices=["prob", "comm", "native"], help="Expert pruning mode")
parser.add_argument("--partial", action="store_true", default=False, help="Only load the first shard for smoke tests")
parser.add_argument("--max_seq_len", type=int, default=-1, help="Optional context limit override")
parser.add_argument("--save_path", type=str, default="", help="Optional JSON output path")
args = parser.parse_args()

assert not (args.groups != "default" and args.groups_dir != "default"), "Cannot specify both --groups and --groups_dir"

import torch
import torch.distributed as dist
import torch.nn.functional as F
from loguru import logger
from safetensors.torch import load_file
from transformers import AutoTokenizer

from config import Qwen3Config
from models.qwen3_moe import Qwen3MoeForCausalLM

logger.remove()
logger.add(sys.stdout, level="INFO")

local_rank = int(os.environ.get("LOCAL_RANK", 0))
device = torch.device(f"cuda:{local_rank}")
torch.cuda.set_device(local_rank)
dist.init_process_group(backend="nccl", init_method="env://", device_id=device)
rank = dist.get_rank()
world_size = dist.get_world_size()

torch.set_default_dtype(torch.bfloat16)
torch.set_default_device(device)

config_path = os.path.join(args.base_path, "config.json")
vllm_config = Qwen3Config(config_path)
if args.layers != -1:
    vllm_config.model_config.hf_config.num_hidden_layers = args.layers
num_layers = vllm_config.model_config.hf_config.num_hidden_layers
num_experts = vllm_config.model_config.hf_config.num_experts
max_positions = getattr(vllm_config.model_config.hf_config, "max_position_embeddings", 2048)
if args.max_seq_len > 0:
    max_positions = min(max_positions, args.max_seq_len)


def conversation_to_input_ids(prompt: str, tokenizer: AutoTokenizer) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def subject_to_display(subject: str) -> str:
    return subject.replace("_", " ")


def format_example(question: str, options: Sequence[str], answer: str = "") -> str:
    lines = [question]
    for label, option in zip(CHOICES, options):
        lines.append(f"{label}. {option}")
    lines.append(f"Answer: {answer}" if answer else "Answer:")
    return "\n".join(lines)


def parse_row(row: Sequence[str]) -> Tuple[str, List[str], str]:
    if len(row) < 6:
        raise ValueError(f"Unexpected MMLU row with {len(row)} columns: {row}")
    question = row[0].strip()
    options = [row[i].strip() for i in range(1, 5)]
    answer = row[5].strip().upper()
    if answer not in CHOICES:
        raise ValueError(f"Unexpected answer label {answer} in row: {row}")
    return question, options, answer


def load_csv_rows(path: str) -> List[Tuple[str, List[str], str]]:
    rows: List[Tuple[str, List[str], str]] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            rows.append(parse_row(row))
    return rows


def build_prompt(subject: str, dev_rows: Sequence[Tuple[str, List[str], str]], question: str, options: Sequence[str], shots: int) -> str:
    header = f"The following are multiple choice questions (with answers) about {subject_to_display(subject)}.\n\n"
    parts = [header]
    for example_question, example_options, example_answer in dev_rows[:shots]:
        parts.append(format_example(example_question, example_options, example_answer))
        parts.append("\n\n")
    parts.append(format_example(question, options, ""))
    return "".join(parts)


def fit_prompt(subject: str, dev_rows: Sequence[Tuple[str, List[str], str]], question: str, options: Sequence[str], tokenizer: AutoTokenizer) -> str:
    max_shots = min(args.shots, len(dev_rows))
    for shots in range(max_shots, -1, -1):
        prompt = build_prompt(subject, dev_rows, question, options, shots)
        wrapped_prompt = conversation_to_input_ids(prompt, tokenizer)
        longest = 0
        for label in CHOICES:
            candidate_ids = tokenizer(wrapped_prompt + f" {label}", add_special_tokens=False).input_ids
            longest = max(longest, len(candidate_ids))
        if longest <= max_positions:
            return wrapped_prompt
    raise RuntimeError(f"Unable to fit prompt within context limit for subject {subject}")


def discover_split_paths(mmlu_dir: str, split: str) -> Tuple[str, str, str]:
    dev_dir = os.path.join(mmlu_dir, "dev")
    split_candidates = [split]
    if split == "val":
        split_candidates.append("validation")
    elif split == "validation":
        split_candidates.append("val")
    for split_name in split_candidates:
        split_dir = os.path.join(mmlu_dir, split_name)
        if os.path.isdir(dev_dir) and os.path.isdir(split_dir):
            return dev_dir, split_dir, split_name
    raise FileNotFoundError(f"Could not find dev/ and {split}/ under {mmlu_dir}")


def list_available_subjects(split_dir: str, split_name: str) -> List[str]:
    pattern = re.compile(rf"^(.*)_{re.escape(split_name)}\.csv$")
    subjects: List[str] = []
    for filename in sorted(os.listdir(split_dir)):
        match = pattern.match(filename)
        if match:
            subjects.append(match.group(1))
    return subjects


def select_subjects(split_dir: str, split_name: str) -> List[str]:
    available = list_available_subjects(split_dir, split_name)
    if args.subjects == "all":
        return available
    requested = [item.strip() for item in args.subjects.split(",") if item.strip()]
    missing = sorted(set(requested) - set(available))
    if missing:
        raise FileNotFoundError(f"Missing subjects in {split_dir}: {missing}")
    return requested


def subject_file(split_dir: str, subject: str, split_name: str) -> str:
    path = os.path.join(split_dir, f"{subject}_{split_name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}")
    return path


def load_examples(tokenizer: AutoTokenizer) -> Tuple[List[MMLUExample], List[str]]:
    dev_dir, eval_dir, split_name = discover_split_paths(args.mmlu_dir, args.split)
    subjects = select_subjects(eval_dir, split_name)
    all_examples: List[MMLUExample] = []
    for subject in subjects:
        dev_rows = load_csv_rows(subject_file(dev_dir, subject, "dev"))
        eval_rows = load_csv_rows(subject_file(eval_dir, subject, split_name))
        if args.limit > 0:
            eval_rows = eval_rows[:args.limit]
        for question, options, answer in eval_rows:
            prompt = fit_prompt(subject, dev_rows, question, options, tokenizer)
            all_examples.append(MMLUExample(subject=subject, question=question, options=options, answer=answer, prompt=prompt))
    return all_examples, subjects


def read_expert_placement(file_path: str) -> torch.Tensor:
    placement = torch.load(file_path, map_location="cpu")
    return torch.tensor(placement).view(-1, num_experts)


def default_group_tensor() -> torch.Tensor:
    placement = list(range(num_experts))
    return torch.tensor(placement * num_layers).view(-1, num_experts)


def sort_group_files(paths: List[str]) -> List[str]:
    def key(path: str) -> Tuple[int, str]:
        name = os.path.basename(path)
        match = re.search(r"steps_(\d+)", name)
        if match:
            return int(match.group(1)), name
        return 10**9, name
    return sorted(paths, key=key)


def resolve_group_files() -> List[str]:
    if args.groups != "default":
        return [args.groups]
    if args.groups_dir != "default":
        files = [os.path.join(args.groups_dir, name) for name in os.listdir(args.groups_dir) if name.endswith(".pt")]
        if not files:
            raise FileNotFoundError(f"No .pt placement files found under {args.groups_dir}")
        return sort_group_files(files)
    return ["default"]


def resolve_base_group() -> Optional[torch.Tensor]:
    if args.base_group == "none":
        return None
    if args.base_group == "default":
        return default_group_tensor()
    return read_expert_placement(args.base_group)


def load_model_weights(model: Qwen3MoeForCausalLM, checkpoint_dir: str) -> None:
    checkpoint_files = sorted(
        [name for name in os.listdir(checkpoint_dir) if name.endswith(".safetensors")],
        key=lambda name: int(name.split("-")[1].split(".")[0]),
    )
    if args.partial:
        checkpoint_files = checkpoint_files[:1]
    for checkpoint_file in checkpoint_files:
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
        if rank == 0:
            logger.info(f"Loading weights from {checkpoint_path}")
        checkpoint = load_file(checkpoint_path)
        model.load_weights(checkpoint.items())
        gc.collect()


def build_model(group_file: str, base_group: Optional[torch.Tensor]) -> Qwen3MoeForCausalLM:
    groups = default_group_tensor() if group_file == "default" else read_expert_placement(group_file)
    model = Qwen3MoeForCausalLM(
        vllm_config=vllm_config,
        groups=groups,
        base_group=base_group,
        topk_p=args.topk_p,
        prune_mode=args.prune_mode,
    )
    load_model_weights(model, args.base_path)
    return model.to(device).eval()


def score_candidates(model: Qwen3MoeForCausalLM, tokenizer: AutoTokenizer, batch_examples: Sequence[MMLUExample]) -> List[str]:
    full_texts: List[str] = []
    prompt_lengths: List[int] = []
    full_lengths: List[int] = []

    for example in batch_examples:
        prompt_ids = tokenizer(example.prompt, add_special_tokens=False).input_ids
        prompt_len = len(prompt_ids)
        for choice in CHOICES:
            full_text = example.prompt + f" {choice}"
            full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
            full_texts.append(full_text)
            prompt_lengths.append(prompt_len)
            full_lengths.append(len(full_ids))

    encoded = tokenizer(full_texts, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = encoded.input_ids.to(device)
    positions = torch.arange(input_ids.shape[1], device=device).unsqueeze(0).expand(input_ids.shape[0], -1)

    with torch.no_grad():
        hidden_states = model(input_ids=input_ids, positions=positions, is_prefill=True)
        logits = model.get_output_logits(hidden_states)
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)

    scores: List[float] = []
    for idx in range(input_ids.shape[0]):
        prompt_len = prompt_lengths[idx]
        full_len = full_lengths[idx]
        target_ids = input_ids[idx, prompt_len:full_len]
        score_slice = log_probs[idx, prompt_len - 1:full_len - 1, :]
        token_scores = score_slice.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        scores.append(float(token_scores.sum().item()))

    predictions: List[str] = []
    for example_idx in range(len(batch_examples)):
        offset = example_idx * len(CHOICES)
        candidate_scores = scores[offset:offset + len(CHOICES)]
        best_idx = max(range(len(CHOICES)), key=lambda idx: candidate_scores[idx])
        predictions.append(CHOICES[best_idx])
    return predictions


def evaluate_group(model: Qwen3MoeForCausalLM, tokenizer: AutoTokenizer, examples: Sequence[MMLUExample], subjects: Sequence[str]) -> Dict[str, object]:
    local_examples = list(examples)[rank::world_size]
    local_real_count = len(local_examples)
    max_count = torch.tensor([local_real_count], dtype=torch.long, device=device)
    dist.all_reduce(max_count, op=dist.ReduceOp.MAX)
    max_count_value = int(max_count.item())

    if max_count_value > local_real_count:
        dummy_example = local_examples[0] if local_examples else examples[0]
        local_examples.extend([dummy_example] * (max_count_value - local_real_count))

    subject_to_index = {subject: idx for idx, subject in enumerate(subjects)}
    local_correct = 0
    local_total = 0
    subject_stats = torch.zeros(len(subjects) * 2, dtype=torch.long, device=device)

    if rank == 0:
        logger.info(
            f"Local questions per rank: real={local_real_count}, padded={len(local_examples)}, bs={args.bs}"
        )

    for start in range(0, len(local_examples), args.bs):
        batch = local_examples[start:start + args.bs]
        predictions = score_candidates(model, tokenizer, batch)
        real_batch_size = max(0, min(local_real_count - start, len(batch)))
        for example, prediction in zip(batch[:real_batch_size], predictions[:real_batch_size]):
            is_correct = int(prediction == example.answer)
            local_correct += is_correct
            local_total += 1
            subject_idx = subject_to_index[example.subject]
            subject_stats[subject_idx * 2] += is_correct
            subject_stats[subject_idx * 2 + 1] += 1
        if rank == 0 and local_total > 0 and local_total % 20 == 0:
            logger.info(f"Rank 0 processed {local_total} local questions")

    totals = torch.tensor([local_correct, local_total], dtype=torch.long, device=device)
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    dist.all_reduce(subject_stats, op=dist.ReduceOp.SUM)

    subject_results: Dict[str, Dict[str, float]] = {}
    for subject, idx in subject_to_index.items():
        correct = int(subject_stats[idx * 2].item())
        total = int(subject_stats[idx * 2 + 1].item())
        accuracy = (correct / total) if total else 0.0
        subject_results[subject] = {"correct": correct, "total": total, "accuracy": accuracy}

    overall_correct = int(totals[0].item())
    overall_total = int(totals[1].item())
    overall_accuracy = (overall_correct / overall_total) if overall_total else 0.0
    return {
        "correct": overall_correct,
        "total": overall_total,
        "accuracy": overall_accuracy,
        "subjects": subject_results,
    }


def placement_name(group_file: str) -> str:
    return os.path.basename(group_file) if group_file != "default" else "default"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.base_path, trust_remote_code=True)
    examples, subjects = load_examples(tokenizer)
    if rank == 0:
        logger.info(f"Loaded {len(examples)} MMLU questions across {len(subjects)} subjects")

    group_files = resolve_group_files()
    base_group = resolve_base_group()
    results: List[Dict[str, object]] = []

    for group_file in group_files:
        name = placement_name(group_file)
        if rank == 0:
            logger.info(f"Evaluating placement: {name}")
        model = build_model(group_file, base_group)
        result = evaluate_group(model, tokenizer, examples, subjects)
        result["placement"] = name
        results.append(result)

        if rank == 0:
            logger.info(
                f"Placement {name}: accuracy={result['accuracy']:.4f} "
                f"({result['correct']}/{result['total']})"
            )
            for subject in subjects:
                subject_result = result["subjects"][subject]
                logger.info(
                    f"  {subject}: {subject_result['accuracy']:.4f} "
                    f"({subject_result['correct']}/{subject_result['total']})"
                )

        del model
        torch.cuda.empty_cache()
        gc.collect()

    if rank == 0 and args.save_path:
        with open(args.save_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        logger.info(f"Saved results to {args.save_path}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
