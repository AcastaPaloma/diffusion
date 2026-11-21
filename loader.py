from pathlib import Path

import numpy as np
from PIL import Image

class PixelDataLoader:
    def __init__(self, split="train", data_dir=None):
        if data_dir is None:
            data_dir = Path(__file__).resolve().parent / "data" / "packed"

        self.data_dir = Path(data_dir)
        self.split = split
        self.images = np.load(
            self.data_dir / f"{split}_images.npy",
            mmap_mode="r",
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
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
        image = np.asarray(self.images[index], dtype=np.float32).transpose(2, 0, 1)
        return image / 255.0

    def display_raw(self, index):
        index = self._resolve_index(index)
        image = Image.fromarray(np.asarray(self.images[index], dtype=np.uint8), "RGBA")
        image.show()
        return image