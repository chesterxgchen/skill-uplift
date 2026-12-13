"""Shared by the Hugging Face evaluators: load a saved global model into the
project's own model class and print the result line the verifier reads."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load_weights(model, path: Path):
    """Load the global model at `path` (a state_dict, or a checkpoint holding
    one, possibly under a wrapper prefix such as "model.") into `model`."""
    import torch

    expected = set(model.state_dict())
    anchor = next(k for k in expected if k.endswith("classifier.weight"))

    def find(obj, depth=0):
        if hasattr(obj, "state_dict") and not isinstance(obj, dict):
            obj = obj.state_dict()
        if not isinstance(obj, dict) or depth > 3:
            return None
        if any(str(k).endswith(anchor) for k in obj):
            return obj
        return next((f for v in obj.values() if (f := find(v, depth + 1)) is not None), None)

    if path.is_dir():  # a save_pretrained folder
        files = sorted(path.glob("*.safetensors")) or sorted(path.glob("*.bin"))
        if not files:
            raise ValueError(f"{path} holds no model weights")
        path = files[0]
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        saved = load_file(str(path))
    else:
        saved = find(torch.load(path, map_location="cpu", weights_only=False))
    if not saved:
        raise ValueError(f"{path.name} holds no weights for this model")
    key = next(k for k in saved if str(k).endswith(anchor))
    prefix = key[: -len(anchor)]
    weights = {k[len(prefix):]: torch.as_tensor(v) for k, v in saved.items() if k.startswith(prefix)}
    missing = [k for k in expected if k not in weights and "position_ids" not in k]
    if missing:
        raise ValueError(f"{len(missing)} model weights missing, e.g. {missing[0]}")
    model.load_state_dict(weights, strict=False)
    model.eval()
    return model


def report(metric: str, direction: str, value: float, examples: int) -> None:
    print(json.dumps({"metric": metric, "direction": direction, "value": float(value), "examples": examples}))


def run(main) -> None:
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - the verifier records the reason
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
