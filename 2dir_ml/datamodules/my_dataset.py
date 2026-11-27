import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MyDataSet(Dataset):
    def __init__(self, npz_file, csv_file=None, transform=None):
        self.npz_file = str(Path(npz_file).expanduser().resolve())
        self.transform = transform
        self._archive = None
        self._archive_pid = None

        with np.load(self.npz_file, allow_pickle=False) as archive:
            keys = list(archive.files)
        if not keys:
            raise ValueError("The spectra NPZ contains no samples.")

        names = []
        for key in keys:
            match = re.fullmatch(r"arr_(\d+)", key)
            if match is None:
                raise ValueError(f"Invalid NPZ key {key!r}; expected arr_<nonnegative integer>.")
            names.append(match.group(1))
        if len({int(name) for name in names}) != len(names):
            raise ValueError("NPZ sample IDs must be unique as integers (e.g. arr_1 and arr_01 conflict).")
        self.img_names = sorted(names, key=int)

        self.protein_ss = None
        self._labels = None
        if csv_file:
            self.protein_ss = pd.read_csv(csv_file, header=None)
            if self.protein_ss.shape[1] < 4:
                raise ValueError("Label CSV must contain metadata, helix, strand and coil columns, without a header.")
            try:
                self._labels = self.protein_ss.iloc[:, 1:4].to_numpy(dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError("Label columns 1:4 must be numeric; the CSV must not have a header.") from exc
            if not np.isfinite(self._labels).all():
                raise ValueError("Label CSV contains NaN or infinite values.")
            if int(self.img_names[-1]) >= len(self._labels):
                raise ValueError("An arr_i sample has no corresponding zero-based row i in the label CSV.")

    def __len__(self):
        return len(self.img_names)

    def _get_archive(self):
        # Each worker owns its ZIP file handle; sharing one after fork or spawn
        # can corrupt concurrent reads. Open lazily instead of once per sample.
        if self._archive is None or self._archive_pid != os.getpid():
            self.close()
            self._archive = np.load(self.npz_file, allow_pickle=False)
            self._archive_pid = os.getpid()
        return self._archive

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img = self._get_archive()[f"arr_{img_name}"]
        if not np.issubdtype(img.dtype, np.number) or np.iscomplexobj(img):
            raise ValueError(f"arr_{img_name} must contain real numeric spectral intensities.")
        if self.transform is not None:
            img = self.transform(img)
        if isinstance(img, np.ndarray):
            img = np.ascontiguousarray(img)
        img = torch.as_tensor(img, dtype=torch.float32)
        if img.ndim == 2:
            img = img.unsqueeze(0)
        if tuple(img.shape) != (1, 224, 224):
            raise ValueError(f"arr_{img_name} has shape {tuple(img.shape)}; expected (224, 224) or (1, 224, 224).")
        if not torch.isfinite(img).all().item():
            raise ValueError(f"arr_{img_name} contains NaN or infinite values after float32 conversion.")

        label = (torch.from_numpy(self._labels[int(img_name)].copy())
                 if self._labels is not None else torch.empty(0, dtype=torch.float32))
        return img, label, img_name

    def close(self):
        if self._archive is not None:
            self._archive.close()
        self._archive = None
        self._archive_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archive"] = None
        state["_archive_pid"] = None
        return state

    def __del__(self):
        if getattr(self, "_archive", None) is not None:
            self._archive.close()
