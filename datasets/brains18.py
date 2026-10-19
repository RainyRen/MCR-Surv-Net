"""NIfTI dataset used by the segmentation evaluation script."""

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class BrainS18Dataset(Dataset):
    def __init__(self, data_root, img_list, sets):
        self.root = Path(data_root)
        self.entries = []
        with open(img_list, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) < 2:
                    raise ValueError(
                        f"{img_list}:{line_number} must contain image and label paths"
                    )
                self.entries.append((fields[0], fields[1]))
        if not self.entries:
            raise ValueError(f"No samples found in {img_list}")
        self.target_size = (sets.input_D, sets.input_H, sets.input_W)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        image_path, _ = self.entries[index]
        image = np.asarray(nib.load(self.root / image_path).get_fdata(), dtype=np.float32)
        if image.ndim != 3:
            raise ValueError(f"Expected a 3-D image, got {image.shape}: {image_path}")
        image = np.nan_to_num(image)
        image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
        image = torch.nn.functional.interpolate(
            image, size=self.target_size, mode="trilinear", align_corners=False
        )
        return image.squeeze(0)
