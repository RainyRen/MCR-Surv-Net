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
}


class WSIProcessor:
    def __init__(self, slide_path, patch_size=256, level=0):
        self.slide = openslide.OpenSlide(slide_path)
        self.patch_size = patch_size
        self.level = level
        
    def get_tissue_mask(self):
        thumbnail = self.slide.get_thumbnail((2048, 2048))
        thumb_arr = np.array(thumbnail)
        gray = rgb2gray(thumb_arr)
        
        thresh = threshold_otsu(gray)
        mask = gray < thresh
        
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
    def __init__(self, wsi_processor, coordinates, transform=None):
        self.wsi = wsi_processor
        self.coords = coordinates
        self.transform = transform
        
    def __len__(self):
        return len(self.coords)
    
    def __getitem__(self, idx):
        x, y = self.coords[idx]
        img = self.wsi.read_region((x, y))
        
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


def main(wsi_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    transform = transforms.Compose([
        transforms.Resize(224), # UNI 输入通常是 224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


    model = get_uni_model()
    model.to(CONFIG['device'])
    model.eval()

    slide_paths = glob.glob(os.path.join(wsi_folder, "*.svs")) + glob.glob(os.path.join(wsi_folder, "*.tif"))
    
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

        dataset = PatchDataset(processor, coords, transform=transform)
        loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=CONFIG['num_workers'])

        slide_features = []
        with torch.no_grad():
            for batch_imgs in loader:
                batch_imgs = batch_imgs.to(CONFIG['device'])
                
                features = model(batch_imgs) 
                slide_features.append(features.cpu())

        all_features = torch.cat(slide_features, dim=0)

        torch.save(all_features, output_file)
        print(f"  [SAVED] Shape: {all_features.shape} -> {output_file}")
        

if __name__ == "__main__":

    INPUT_DIR = "./data/wsis"     
    OUTPUT_DIR = "./data/features"
    
    main(INPUT_DIR, OUTPUT_DIR)