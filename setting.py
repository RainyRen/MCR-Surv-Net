"""Command-line options shared by the segmentation evaluation entry point."""

import argparse


def parse_opts(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate 3-D brain segmentation.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--img_list", required=True,
                        help="Text file with '<image> <label>' per line.")
    parser.add_argument("--resume_path", required=True)
    parser.add_argument("--model", default="resnet", choices=["resnet"])
    parser.add_argument("--model_depth", type=int, default=50,
                        choices=[10, 18, 34, 50, 101, 152, 200])
    parser.add_argument("--resnet_shortcut", default="B", choices=["A", "B"])
    parser.add_argument("--input_D", type=int, default=40)
    parser.add_argument("--input_H", type=int, default=400)
    parser.add_argument("--input_W", type=int, default=400)
    parser.add_argument("--n_seg_classes", type=int, default=2)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--gpu_id", type=int, nargs="+", default=[0])
    parser.add_argument("--target_type", default="normal")
    parser.add_argument("--phase", default="test")
    parser.add_argument("--pretrain_path", default=None)
    parser.add_argument("--new_layer_names", nargs="+", default=["conv_seg"])
    return parser.parse_args(argv)
