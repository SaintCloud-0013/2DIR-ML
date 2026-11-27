import random

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from .my_dataset import MyDataSet


def collate_batch(batch):
    """A module-level collator compatible with macOS/Windows spawn workers."""
    images, labels, img_names = zip(*batch)
    return torch.stack(images), torch.stack(labels), tuple(img_names)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def setup_dataloaders(args):
    """Return train, validation, and optional chronological test loaders.

    Fine-tuning takes a *complete* trajectory ordered by the numeric arr_i
    suffix: its first 40% is split 9:1, and its last 60% is held out for test.
    Pretraining randomly splits the complete input 8:2. The effective split
    positions are saved in args.split_indices for checkpoint provenance.
    """
    mode = getattr(args, "mode", "pretrain")
    if mode not in ("pretrain", "finetune"):
        raise ValueError("mode must be 'pretrain' or 'finetune'.")
    seed = getattr(args, "seed", 42)
    if not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be in [0, 2**32).")
    train_size = getattr(args, "train_size", None)
    if train_size is None:
        train_size = 0.9 if mode == "finetune" else 0.8
    if not 0 < train_size < 1:
        raise ValueError("train_size must be a fraction strictly between 0 and 1.")
    args.train_size = train_size
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    num_workers = getattr(args, "num_workers", 0)
    if num_workers < 0:
        raise ValueError("num_workers must be nonnegative.")
    if not getattr(args, "ss_content_file", None):
        raise ValueError("Training requires a label CSV (--ss_content_file).")

    dataset = MyDataSet(args.ir_file, args.ss_content_file)
    if mode == "finetune":
        fraction = getattr(args, "fine_tune_fraction", 0.4)
        if not 0 < fraction < 1:
            raise ValueError("fine_tune_fraction must be strictly between 0 and 1.")
        boundary = int(len(dataset) * fraction)
        candidate_indices = list(range(boundary))
        test_indices = list(range(boundary, len(dataset)))
    else:
        candidate_indices = list(range(len(dataset)))
        test_indices = []
    if len(candidate_indices) < 2:
        raise ValueError("The training/validation portion must contain at least two samples.")
    if int(len(candidate_indices) * train_size) < 1:
        raise ValueError("train_size leaves an empty training set.")

    train_indices, val_indices = train_test_split(
        candidate_indices, train_size=train_size, random_state=seed)
    train_samples = getattr(args, "train_samples", None)
    if train_samples is not None:
        if not 1 <= train_samples <= len(train_indices):
            raise ValueError(f"train_samples must be between 1 and {len(train_indices)}.")
        # train_test_split already randomized this list. Prefixes give nested
        # sample-size experiments without changing validation or test data.
        train_indices = train_indices[:train_samples]
    args.split_indices = {
        "train": [int(i) for i in train_indices],
        "val": [int(i) for i in val_indices],
        "test": [int(i) for i in test_indices],
    }

    def make_loader(indices, shuffle, offset):
        generator = torch.Generator().manual_seed(seed + offset)
        return DataLoader(
            Subset(dataset, indices), batch_size=args.batch_size,
            shuffle=shuffle, num_workers=num_workers, collate_fn=collate_batch,
            worker_init_fn=seed_worker, generator=generator)

    train_loader = make_loader(train_indices, True, 0)
    val_loader = make_loader(val_indices, False, 1)
    test_loader = make_loader(test_indices, False, 2) if test_indices else None
    return train_loader, val_loader, test_loader
