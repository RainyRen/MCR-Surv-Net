import argparse
import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import openslide
from skimage.color import rgb2gray
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu
import timm
from huggingface_hub import login


CONFIG = {
    "patch_size": 256,
    "level": 0,
    "batch_size": 32,
    "num_workers": 4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "background_thresh": 0.8,
    "stain_normalization": "none",  # "none" or "vahadane"
}


class _PILSlide:
    """Small OpenSlide-compatible adapter for pyramid-free PNG slides."""

    def __init__(self, path):
        self.image = Image.open(path).convert("RGB")
        self.level_dimensions = [self.image.size]

    def get_thumbnail(self, size):
        thumbnail = self.image.copy()
        thumbnail.thumbnail(size, Image.Resampling.BILINEAR)
        return thumbnail

    def read_region(self, location, level, size):
        x, y = location
        width, height = size
        patch = Image.new("RGB", size, "white")
        source = self.image.crop((x, y, x + width, y + height))
        patch.paste(source, (0, 0))
        return patch


def vahadane_normalize(image, target_image=None, normalizer=None):
    """Normalize H&E stain appearance using torchstain when explicitly enabled."""
    try:
        import torchstain
    except ImportError as exc:
        raise ImportError(
            "Vahadane normalization requires optional dependency torchstain. "
            "Install it from requirements.txt before enabling it."
        ) from exc
    if normalizer is None:
        if target_image is None:
            raise ValueError("A target stain image is required for Vahadane normalization")
        normalizer = torchstain.normalizers.VahadaneNormalizer(backend="torch")
        target_tensor = torch.from_numpy(np.asarray(target_image)).permute(2, 0, 1).float()
        normalizer.fit(target_tensor)
    source_tensor = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float()
    normalized, _, _ = normalizer.normalize(I=source_tensor)
    return normalized.permute(1, 2, 0).byte().numpy()


class WSIProcessor:
    def __init__(self, slide_path, patch_size=256, level=0):
        self.slide = (
            _PILSlide(slide_path)
            if slide_path.lower().endswith(".png")
            else openslide.OpenSlide(slide_path)
        )
        self.patch_size = patch_size
        self.level = level

    def get_tissue_mask(self):
        thumbnail = self.slide.get_thumbnail((2048, 2048))
        thumb_arr = np.array(thumbnail)
        hsv = rgb2hsv(thumb_arr)
        # Saturation/value separate stained tissue from near-white slide background.
        saturation = hsv[..., 1]
        value = hsv[..., 2]
        mask = (saturation > 0.05) & (value < 0.98)
        if not np.any(mask):
            gray = rgb2gray(thumb_arr)
            mask = gray < threshold_otsu(gray)

        return mask, thumbnail.size

    def get_patch_coordinates(self):
        width, height = self.slide.level_dimensions[self.level]
        mask, thumb_size = self.get_tissue_mask()

        scale_x = width / thumb_size[0]
        scale_y = height / thumb_size[1]

        patches = []

        for y in range(0, height, self.patch_size):
            for x in range(0, width, self.patch_size):

                thumb_x = int(x / scale_x)
                thumb_y = int(y / scale_y)

                if thumb_x >= thumb_size[0] or thumb_y >= thumb_size[1]:
                    continue

                if mask[thumb_y, thumb_x]:
                    patches.append((x, y))

        return patches

    def read_region(self, location):
        return self.slide.read_region(location, self.level, (self.patch_size, self.patch_size)).convert("RGB")


class PatchDataset(Dataset):
    def __init__(self, wsi_processor, coordinates, transform=None,
                 stain_normalization="none", target_stain=None, normalizer=None):
        self.wsi = wsi_processor
        self.coords = coordinates
        self.transform = transform
        self.stain_normalization = stain_normalization
        self.target_stain = target_stain
        self.normalizer = normalizer

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        x, y = self.coords[idx]
        img = self.wsi.read_region((x, y))
        if self.stain_normalization == "vahadane":
            img = Image.fromarray(vahadane_normalize(
                np.asarray(img), self.target_stain, self.normalizer
            ))

        if self.transform:
            img = self.transform(img)
        return img


def get_uni_model():

    model = timm.create_model("hf_hub:mahmoodlab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)

    if hasattr(model, 'head'):
        model.head = nn.Identity()
    elif hasattr(model, 'fc'):
        model.fc = nn.Identity()

    return model


class AttentionPool(nn.Module):
    """Gated attention pooling over patch embeddings."""

    def __init__(self, input_dim):
        super().__init__()
        hidden = max(1, input_dim // 4)
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, features):
        weights = torch.softmax(self.attention(features).squeeze(-1), dim=0)
        return (features * weights.unsqueeze(-1)).sum(dim=0), weights


def main(wsi_folder, output_folder, stain_normalization="none", target_stain_path=None,
         attention_checkpoint=None):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    CONFIG["stain_normalization"] = stain_normalization
    target_stain = None
    stain_normalizer = None
    if target_stain_path:
        target_stain = np.asarray(Image.open(target_stain_path).convert("RGB"))
    if stain_normalization == "vahadane":
        if target_stain is None:
            raise ValueError("--target-stain is required with Vahadane normalization")
        import torchstain
        stain_normalizer = torchstain.normalizers.VahadaneNormalizer(backend="torch")
        stain_normalizer.fit(torch.from_numpy(target_stain).permute(2, 0, 1).float())

    transform = transforms.Compose([
        transforms.Resize(224), # UNI 输入通常是 224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


    model = get_uni_model()
    model.to(CONFIG['device'])
    model.eval()

    slide_paths = (
        glob.glob(os.path.join(wsi_folder, "*.svs"))
        + glob.glob(os.path.join(wsi_folder, "*.tif"))
        + glob.glob(os.path.join(wsi_folder, "*.png"))
    )

    print(f"Found {len(slide_paths)} slides to process.")

    for slide_path in slide_paths:
        slide_name = os.path.basename(slide_path).split('.')[0]
        output_file = os.path.join(output_folder, f"{slide_name}_features.pt")

        if os.path.exists(output_file):
            print(f"Skipping {slide_name}, already exists.")
            continue

        print(f"\nProcessing: {slide_name}...")

        processor = WSIProcessor(slide_path, patch_size=CONFIG['patch_size'], level=CONFIG['level'])

        coords = processor.get_patch_coordinates()
        if len(coords) == 0:
            print("  [WARNING] No tissue detected!")
            continue

        dataset = PatchDataset(
            processor, coords, transform=transform,
            stain_normalization=CONFIG["stain_normalization"],
            target_stain=target_stain,
            normalizer=stain_normalizer,
        )
        loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=CONFIG['num_workers'])

        slide_features = []
        with torch.no_grad():
            for batch_imgs in loader:
                batch_imgs = batch_imgs.to(CONFIG['device'])

                features = model(batch_imgs)
                slide_features.append(features.cpu())

        all_features = torch.cat(slide_features, dim=0)

        torch.save(all_features, output_file)
        if attention_checkpoint:
            pool = AttentionPool(all_features.shape[1])
            checkpoint = torch.load(attention_checkpoint, map_location="cpu")
            state_dict = checkpoint.get("state_dict", checkpoint)
            pool.load_state_dict(state_dict)
            pool.eval()
            with torch.no_grad():
                pooled, attention = pool(all_features)
            torch.save(
                {"embedding": pooled, "attention": attention, "coordinates": coords},
                os.path.join(output_folder, f"{slide_name}_attention_pool.pt"),
            )
        print(f"  [SAVED] Shape: {all_features.shape} -> {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract UNI features from WSIs.")
    parser.add_argument("--input-dir", default="./data/wsis")
    parser.add_argument("--output-dir", default="./data/features")
    parser.add_argument("--stain-normalization", choices=["none", "vahadane"], default="none")
    parser.add_argument("--target-stain", help="RGB reference image for Vahadane normalization")
    parser.add_argument("--attention-checkpoint",
                        help="Trained AttentionPool state dict for patient-level aggregation")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir, args.stain_normalization, args.target_stain,
         args.attention_checkpoint)