"""Reproducibility for Python, NumPy, PyTorch, and DataLoader workers."""

import os
import random

import numpy as np
import torch


def seed_everything(seed=42, deterministic=True, strict=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    # Some CUDA interpolation gradients lack deterministic implementations.
    # Best-effort mode warns; strict mode fails rather than silently deviating.
    torch.use_deterministic_algorithms(deterministic, warn_only=not strict)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    # Avoid workers each starting a full CPU thread pool.
    torch.set_num_threads(1)
    import cv2
    import SimpleITK as sitk

    cv2.setNumThreads(0)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def rng_state():
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), *state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], np.asarray(s[1], dtype=np.uint32), s[2], s[3], s[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
