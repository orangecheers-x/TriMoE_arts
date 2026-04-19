from pathlib import Path

import torch


_capture_dir = None
_rank = None
_current_request_id = None
_expert_selections = {}
_routing_weights = {}


def init_capture(capture_dir, rank):
    global _capture_dir, _rank, _expert_selections, _routing_weights, _current_request_id
    _capture_dir = Path(capture_dir)
    _capture_dir.mkdir(parents=True, exist_ok=True)
    _rank = int(rank)
    _current_request_id = None
    _expert_selections = {}
    _routing_weights = {}


def set_current_request(request_id):
    global _current_request_id
    _current_request_id = int(request_id)
    key = f"expert_dicts_{_current_request_id}"
    _expert_selections.setdefault(key, {})
    _routing_weights.setdefault(key, {})


def record_layer_capture(layer_idx, selected_experts, routing_weights):
    if _capture_dir is None or _current_request_id is None:
        return
    key = f"expert_dicts_{_current_request_id}"
    _expert_selections[key][int(layer_idx)] = selected_experts.detach().to(
        device="cpu", dtype=torch.int16
    ).clone()
    _routing_weights[key][int(layer_idx)] = routing_weights.detach().to(
        device="cpu", dtype=torch.float32
    ).clone()


def finalize_capture():
    if _capture_dir is None or _rank is None:
        return
    expert_path = _capture_dir / f"expert_selections_rank{_rank}.pt"
    weight_path = _capture_dir / f"routing_weights_rank{_rank}.pt"
    torch.save(_expert_selections, expert_path)
    torch.save(_routing_weights, weight_path)
    print(f"[capture] saved {expert_path}")
    print(f"[capture] saved {weight_path}")
