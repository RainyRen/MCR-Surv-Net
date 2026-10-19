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


def load_nifti_image(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"图像文件不存在: {file_path}")

    nii_img = nib.load(file_path)
    image_data = nii_img.get_fdata()
    affine = nii_img.affine

    return image_data, affine


def n4_bias_field_correction(image, mask):
    """Run N4 correction when SimpleITK is available, preserving array geometry."""
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ImportError(
            "MRI preprocessing requires SimpleITK for N4 bias correction. "
            "Install requirements.txt or disable correction explicitly."
        ) from exc
    itk_image = sitk.GetImageFromArray(image.astype(np.float32))
    itk_mask = sitk.GetImageFromArray((mask > 0).astype(np.uint8))
    corrected = sitk.N4BiasFieldCorrection(itk_image, itk_mask)
    return sitk.GetArrayFromImage(corrected).astype(np.float32)


def prepare_tumor_voi(image, roi_mask, affine, target_spacing=(1.0, 1.0, 10.0),
                      margin=0, apply_n4=True):
    """Resample, crop, and normalize a tumor VOI using the manuscript protocol."""
    if image.shape != roi_mask.shape or image.ndim != 3:
        raise ValueError("Image and ROI must be matching three-dimensional arrays")
    if not np.any(roi_mask > 0):
        raise ValueError("ROI mask contains no foreground voxels")
    if apply_n4:
        image = n4_bias_field_correction(image, roi_mask)
    spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    zoom = spacing / np.asarray(target_spacing, dtype=np.float32)
    image = ndimage.zoom(image, zoom, order=3, mode="nearest")
    roi_mask = ndimage.zoom(roi_mask.astype(np.float32), zoom, order=0) > 0.5
    positions = np.argwhere(roi_mask)
    if positions.size == 0:
        raise ValueError("ROI mask contains no foreground voxels after resampling")
    lower = np.maximum(positions.min(axis=0) - margin, 0)
    upper = np.minimum(positions.max(axis=0) + margin + 1, roi_mask.shape)
    slices = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))
    image = image[slices]
    roi_mask = roi_mask[slices]
    return image, roi_mask


def normalize_image(image, roi_mask=None):
    """Z-score intensity using the tumor VOI rather than the whole volume."""
    values = image if roi_mask is None else image[roi_mask > 0]
    if values.size == 0:
        raise ValueError("ROI mask contains no foreground voxels")
    mean = float(values.mean())
    std = float(values.std())
    if std == 0:
        return np.zeros_like(image, dtype=np.float32)
    return ((image - mean) / std).astype(np.float32)


def apply_roi_mask(image, roi_mask):
    if image.shape != roi_mask.shape:
        raise ValueError(f"图像尺寸 {image.shape} 与掩膜尺寸 {roi_mask.shape} 不匹配")

    binary_mask = (roi_mask > 0).astype(np.float32)

    masked_image = image * binary_mask

    return masked_image


def preprocess_image(
    image,
    target_size=(56, 448, 448),
    normalize=True,
    roi_mask=None,
):
    if normalize:
        image = normalize_image(image, roi_mask)

    if image.shape != target_size:
        scale_factors = [
            target_size[0] / image.shape[0],
            target_size[1] / image.shape[1],
            target_size[2] / image.shape[2],
        ]
        image = ndimage.zoom(image, scale_factors, order=3, mode="nearest")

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

    image, affine = load_nifti_image(image_path)
    roi_mask, _ = load_nifti_image(roi_mask_path)
    image, roi_mask = prepare_tumor_voi(image, roi_mask, affine)
    masked_image = apply_roi_mask(image, roi_mask)
    image_tensor = preprocess_image(masked_image, target_size=target_size, roi_mask=roi_mask)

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
        use_cuda=not args.no_cuda,
    )

    np.save(args.output_path, features)


if __name__ == '__main__':
    main()
