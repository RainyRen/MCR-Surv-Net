#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import nibabel as nib
from scipy import ndimage
from model import generate_model
from setting import parse_opts
import torch.serialization

__name__ = 'models.resnet'
SAFE_GLOBALS = [__name__]


def load_nifti_image(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"图像文件不存在: {file_path}")
    
    nii_img = nib.load(file_path)
    image_data = nii_img.get_fdata()
    affine = nii_img.affine
    
    return image_data, affine


def normalize_image(image):
    image = np.clip(image, np.percentile(image, 1), np.percentile(image, 99))

    min_val = image.min()
    max_val = image.max()
    if max_val > min_val:
        normalized = (image - min_val) / (max_val - min_val)
    else:
        normalized = image
    
    return normalized.astype(np.float32)


def apply_roi_mask(image, roi_mask):
    if image.shape != roi_mask.shape:
        raise ValueError(f"图像尺寸 {image.shape} 与掩膜尺寸 {roi_mask.shape} 不匹配")

    binary_mask = (roi_mask > 0).astype(np.float32)

    masked_image = image * binary_mask
    
    return masked_image


def preprocess_image(image, target_size=(56, 448, 448), normalize=True):
    if normalize:
        image = normalize_image(image)
    
    if image.shape != target_size:
        scale_factors = [
            target_size[0] / image.shape[0],
            target_size[1] / image.shape[1],
            target_size[2] / image.shape[2]
        ]
        image = ndimage.interpolation.zoom(image, scale_factors, order=1, mode='nearest')
    
    image = np.expand_dims(image, axis=0)
    

    image_tensor = torch.from_numpy(image).float()
    
    return image_tensor


def load_pretrained_model(pretrain_path, model_depth=50, resnet_shortcut='B', 
                         input_D=56, input_H=448, input_W=448, 
                         n_seg_classes=2, no_cuda=False, gpu_id=[0]):
    class ModelConfig:
        def __init__(self):
            self.model = 'resnet'
            self.model_depth = model_depth
            self.resnet_shortcut = resnet_shortcut
            self.input_D = input_D
            self.input_H = input_H
            self.input_W = input_W
            self.n_seg_classes = n_seg_classes
            self.no_cuda = no_cuda
            self.gpu_id = gpu_id
            self.phase = 'train'  # 设置为train以便加载预训练权重
            self.pretrain_path = pretrain_path
            self.new_layer_names = ['conv_seg']
    
    opt = ModelConfig()
    
    if pretrain_path and os.path.exists(pretrain_path):
        model, _ = generate_model(opt)
    else:
        opt.pretrain_path = None
        model, _ = generate_model(opt)
    
    model.eval()
    return model


def extract_features(model, image_tensor, use_cuda=True):
    if use_cuda and torch.cuda.is_available():
        image_tensor = image_tensor.cuda()
        model = model.cuda()
    
    with torch.no_grad():
        if hasattr(model, 'module'):
            features = model.module.forward_features(image_tensor)
        else:
            features = model.forward_features(image_tensor)

        features = features.cpu().numpy()
    
    return features


def process_single_image(image_path, roi_mask_path, model, 
                         target_size=(56, 448, 448), use_cuda=True):

    image, _ = load_nifti_image(image_path)
    roi_mask, _ = load_nifti_image(roi_mask_path)
    masked_image = apply_roi_mask(image, roi_mask)
    image_tensor = preprocess_image(masked_image, target_size=target_size)
    
    image_tensor = image_tensor.unsqueeze(0)
    features = extract_features(model, image_tensor, use_cuda=use_cuda)
    
    return features


def main():
    parser = argparse.ArgumentParser(description='提取MRI图像深度特征')
    parser.add_argument('--image_path', type=str, required=True,
                        help='MRI T2图像路径 (NIfTI)')
    parser.add_argument('--roi_mask_path', type=str, required=True,
                        help='ROI掩膜路径 (NIfTI)')
    parser.add_argument('--pretrain_path', type=str, required=True,
                        help='预训练权重路径')
    parser.add_argument('--model_depth', type=int, default=50,
                        choices=[10, 18, 34, 50, 101, 152, 200],
                        help='ResNet深度')
    parser.add_argument('--resnet_shortcut', type=str, default='B',
                        choices=['A', 'B'],
                        help='ResNet shortcut类型 (默认: B)')
    parser.add_argument('--input_D', type=int, default=40,
                        help='输入深度')
    parser.add_argument('--input_H', type=int, default=400,
                        help='输入高度')
    parser.add_argument('--input_W', type=int, default=400,
                        help='输入宽度')
    parser.add_argument('--output_path', type=str, default='features.npy',
                        help='特征保存路径')
    parser.add_argument('--no_cuda', action='store_true',
                        help='不使用CUDA')
    parser.add_argument('--gpu_id', type=int, nargs='+', default=[0],
                        help='GPU ID列表')
    
    args = parser.parse_args()
    
    # 加载模型
    print('=' * 50)
    print('加载预训练模型...')
    print(f'模型深度: ResNet-{args.model_depth}')
    print(f'Shortcut类型: {args.resnet_shortcut}')
    print('=' * 50)
    
    model = load_pretrained_model(
        pretrain_path=args.pretrain_path,
        model_depth=args.model_depth,
        resnet_shortcut=args.resnet_shortcut,
        input_D=args.input_D,
        input_H=args.input_H,
        input_W=args.input_W,
        no_cuda=args.no_cuda,
        gpu_id=args.gpu_id
    )
    
    features = process_single_image(
        image_path=args.image_path,
        roi_mask_path=args.roi_mask_path,
        model=model,
        target_size=(args.input_D, args.input_H, args.input_W),
        use_cuda=not args.no_cuda
    )
    
    np.save(args.output_path, features)


if __name__ == '__main__':
    main()

