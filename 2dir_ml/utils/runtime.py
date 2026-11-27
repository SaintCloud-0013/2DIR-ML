import random
import warnings
from collections.abc import Mapping

import numpy as np
import torch


def resolve_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu or --device auto.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; use --device cpu or --device auto.")
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Repeatability on a fixed environment; this is not a cross-device guarantee.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_model_weights(model, path, device="cpu", legacy_residual=None):
    """Load strictly, keeping residual semantics explicit for metadata-free weights.

    New checkpoints carry config.legacy_residual. A plain original state_dict
    has no such metadata: default to the corrected architecture with a warning,
    or explicitly select --legacy_residual to reproduce the old forward pass.
    The returned dictionary contains lightweight metadata only (no model or
    optimizer tensors), and is empty for plain state_dict files.
    """
    # Load on CPU first so GPU-saved weights also work on CPU/MPS machines.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Expected a state_dict or a training checkpoint dictionary.")
    checkpoint = {}
    if "model_state_dict" in payload:
        checkpoint = dict(payload)
        state_dict = payload["model_state_dict"]
    elif "state_dict" in payload:
        checkpoint = dict(payload)
        state_dict = payload["state_dict"]
    else:
        state_dict = payload

    config = checkpoint.get("config", {})
    stored_mode = config.get("legacy_residual") if isinstance(config, Mapping) else None
    if stored_mode is not None and not isinstance(stored_mode, bool):
        raise ValueError("Checkpoint legacy_residual metadata must be a boolean.")
    if legacy_residual is None:
        legacy_residual = stored_mode
        if legacy_residual is None:
            legacy_residual = False
            warnings.warn(
                "Weights have no residual-mode metadata. Using the corrected residual "
                "connection. Use --legacy_residual only if these weights were trained "
                "with the original attention-output-doubling implementation.",
                UserWarning,
                stacklevel=2,
            )
    elif stored_mode is not None and bool(legacy_residual) != stored_mode:
        warnings.warn(
            "Overriding the checkpoint's residual mode changes its forward computation.",
            UserWarning,
            stacklevel=2,
        )

    model.load_state_dict(state_dict, strict=True)
    model.legacy_residual = bool(legacy_residual)
    for block in model.blocks:
        block.legacy_residual = bool(legacy_residual)
    model.to(device)
    return {key: value for key, value in checkpoint.items()
            if key not in {"model_state_dict", "state_dict", "optimizer_state_dict", "scheduler_state_dict"}}
