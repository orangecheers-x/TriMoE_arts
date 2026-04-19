import argparse
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge per-rank MoE capture files into one routing trace."
    )
    parser.add_argument(
        "--capture_dir",
        type=str,
        required=True,
        help="Directory containing expert_selections_rank*.pt files.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="",
        help="Experiment name. If --output is omitted, writes ../data/mergeds/<name>.pt.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional explicit output path.",
    )
    parser.add_argument(
        "--expected_ranks",
        type=int,
        default=-1,
        help="Optional sanity check for the number of rank files.",
    )
    return parser.parse_args()


def request_index(key):
    prefix = "expert_dicts_"
    if isinstance(key, str) and key.startswith(prefix):
        suffix = key[len(prefix):]
        if suffix.isdigit():
            return int(suffix)
    return key


def resolve_output_path(args):
    if args.output:
        return Path(args.output)
    if not args.name:
        raise ValueError("Either --name or --output must be provided.")
    data_dir = Path(__file__).resolve().parents[1] / "data" / "mergeds"
    return data_dir / f"{args.name}.pt"


def main():
    args = parse_args()
    capture_dir = Path(args.capture_dir)
    rank_files = sorted(capture_dir.glob("expert_selections_rank*.pt"))
    if not rank_files:
        raise FileNotFoundError(f"No expert_selections_rank*.pt files found in {capture_dir}")
    if args.expected_ranks != -1 and len(rank_files) != args.expected_ranks:
        raise ValueError(
            f"Expected {args.expected_ranks} rank files, found {len(rank_files)} in {capture_dir}"
        )

    merged = {}
    for rank_file in rank_files:
        rank_data = torch.load(rank_file, map_location="cpu")
        for key, value in rank_data.items():
            if key in merged:
                raise KeyError(f"Duplicate request key {key} found while reading {rank_file}")
            merged[key] = value

    merged = dict(sorted(merged.items(), key=lambda item: request_index(item[0])))
    output_path = resolve_output_path(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, output_path)

    print(f"Merged {len(rank_files)} rank files")
    print(f"Merged {len(merged)} requests")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
