from pathlib import Path

import numpy as np
import torch
from PIL import Image


class PixelDataLoader:
    def __init__(self, split="train", data_dir=None, device=None):
        if data_dir is None:
            # vae/ lives one level below the project root, where data/ is.
            data_dir = Path(__file__).resolve().parent.parent / "data" / "packed"

        self.data_dir = Path(data_dir)
        self.split = split
        self.device = device
        self.images = np.load(
            self.data_dir / f"{split}_images.npy",
            mmap_mode="r",
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.load_batch(range(*index.indices(len(self))))
        return self.load_tensor(index)

    def _resolve_index(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError("index must be an integer")
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return int(index)

    def load_tensor(self, index):
        index = self._resolve_index(index)
        image = np.asarray(self.images[index, ..., :3], dtype=np.float32).transpose(2, 0, 1)
        tensor = torch.from_numpy(image / 255.0)
        return tensor.to(self.device) if self.device else tensor

    def load_batch(self, indices):
        indices = [self._resolve_index(i) for i in indices]
        if not indices:
            raise ValueError("indices must not be empty")

        # Vectorized batch read: (B, H, W, C) -> (B, C, H, W)
        batch = np.asarray(self.images[indices, ..., :3], dtype=np.float32).transpose(0, 3, 1, 2)
        tensor = torch.from_numpy(batch / 255.0)
        return tensor.to(self.device) if self.device else tensor

    def iter_batches(self, batch_size=64, shuffle=True, drop_last=False, seed=None):
        rng = np.random.default_rng(seed)
        indices = np.arange(len(self))
        if shuffle:
            rng.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            if drop_last and len(batch_idx) < batch_size:
                break
            yield self.load_batch(batch_idx)

    def display_raw(self, index):
        index = self._resolve_index(index)
        image = Image.fromarray(np.asarray(self.images[index, ..., :3], dtype=np.uint8), "RGB")
        image.show()
        return image