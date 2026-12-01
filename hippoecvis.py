import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.modules.conv import EntorhinalHippocampusSystem


def hex_to_bgr(hex_color):
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join([c * 2 for c in hex_color])
    if len(hex_color) != 6:
        raise ValueError(f"Invalid HEX color: {hex_color}")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)


def draw_highlight_star(image, x, y, size=30, color=(23, 115, 234)):
    overlay = image.copy()
    cv2.circle(overlay, (x, y), size + 5, color, -1)
    cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
    pts = np.array(
        [
            [x, y - size],
            [x + size * 0.588, y + size * 0.809],
            [x - size * 0.951, y - size * 0.309],
            [x + size * 0.951, y - size * 0.309],
            [x - size * 0.588, y + size * 0.809],
        ],
        np.int32,
    )
    cv2.fillPoly(image, [pts], color)
    cv2.polylines(image, [pts], True, (255, 255, 255), 2)
    return image


class GeoPriorVis(nn.Module):
    def __init__(self, embed_dim, num_heads, initial_value, heads_range, num_global_entries=64, weight_path=None):
        super().__init__()
        self.num_global_entries = num_global_entries
        self.global_prior = None
        self._init_done = False
        self.num_heads = num_heads
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.weight = nn.Parameter(torch.ones(2, 1, 1, 1), requires_grad=True)
        decay = torch.log(
            1 - 2 ** (-initial_value - heads_range * torch.arange(num_heads, dtype=torch.float) / num_heads)
        )
        self.register_buffer("angle", angle)
        self.register_buffer("decay", decay)
        self.proaug = EntorhinalHippocampusSystem(in_channels=1, num_frequencies=16)
        if weight_path is not None and os.path.exists(weight_path):
            checkpoint = torch.load(weight_path, map_location="cpu")
            if "model_state_dict" in checkpoint:
                self.load_state_dict(checkpoint["model_state_dict"], strict=False)
            else:
                self.load_state_dict(checkpoint, strict=False)
            print(f"Loaded weights from {weight_path}")
        self.eval()

    def generate_depth_decay(self, H, W, depth_grid):
        B, _, H, W = depth_grid.shape
        grid_d = depth_grid.reshape(B, H * W, 1)
        mask_d = grid_d[:, :, None, :] - grid_d[:, None, :, :]
        mask_d = (mask_d.abs()).sum(dim=-1)
        mask_d = mask_d.unsqueeze(1) * self.decay[None, :, None, None]
        return mask_d

    def generate_pos_decay(self, H, W):
        index_h = torch.arange(H).to(self.decay)
        index_w = torch.arange(W).to(self.decay)
        grid = torch.meshgrid([index_h, index_w], indexing="ij")
        grid = torch.stack(grid, dim=-1).reshape(H * W, 2)
        mask = grid[:, None, :] - grid[None, :, :]
        mask = (mask.abs()).sum(dim=-1)
        mask = mask * self.decay[:, None, None]
        return mask

    def forward(self, HW_tuple, rgb, thermal_map, depth_map, temporal):
        thermal_map = thermal_map.mean(dim=1, keepdim=True)
        depth_map = depth_map.mean(dim=1, keepdim=True)
        temporal = temporal.mean(dim=1, keepdim=True)
        depth_map = F.interpolate(depth_map, size=HW_tuple, mode="bilinear", align_corners=False)
        thermal_map = F.interpolate(thermal_map, size=HW_tuple, mode="bilinear", align_corners=False)
        temporal = F.interpolate(temporal, size=HW_tuple, mode="bilinear", align_corners=False)
        H, W = HW_tuple
        index = torch.arange(H * W).to(self.decay)
        sin = torch.sin(index[:, None] * self.angle[None, :])
        sin = sin.reshape(H, W, -1)
        cos = torch.cos(index[:, None] * self.angle[None, :])
        cos = cos.reshape(H, W, -1)
        geo_mask = self.generate_pos_decay(H, W)
        with torch.no_grad():
            msc_output = self.proaug(depth_map, thermal_map, temporal)
        fusion_mask = self.generate_depth_decay(H, W, msc_output)
        geo_only = geo_mask
        fusion_only = fusion_mask
        combined_mask = self.weight[0] * geo_mask + self.weight[1] * fusion_mask
        return (sin, cos), geo_only, fusion_only, combined_mask, msc_output


def visualize_prior_comparison(
    RGB_path, Depth_path, Thermal_path, weight_path=None, x=0, y=0, img_size=(480, 640), patch_size=20, output_dir="./"
):
    H, W = img_size
    patch_h, patch_w = H // patch_size, W // patch_size
    index_num = int(x // patch_size) + int((y // patch_size + 1) * patch_w)
    idx = index_num

    depth_img = cv2.imread(Depth_path, -1)
    if len(depth_img.shape) == 3:
        depth_img = np.mean(depth_img, axis=2)
    depth_img = cv2.resize(depth_img, dsize=(patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
    depth_tensor = torch.tensor(depth_img).float().reshape(1, 1, patch_h, patch_w)

    thermal_img = cv2.imread(Thermal_path, cv2.IMREAD_GRAYSCALE)
    thermal_img = cv2.resize(thermal_img, dsize=(patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
    thermal_tensor = torch.tensor(thermal_img).float().reshape(1, 1, patch_h, patch_w)

    rgb_img = cv2.imread(RGB_path)
    rgb_img = cv2.resize(rgb_img, dsize=(W, H), interpolation=cv2.INTER_LINEAR)

    temporal_tensor = depth_tensor.clone()

    vis_module = GeoPriorVis(embed_dim=128, num_heads=4, initial_value=2, heads_range=4, weight_path=weight_path)

    with torch.no_grad():
        (_sin, _cos), geo_only, fusion_only, _combined_mask_orig, msc_output = vis_module(
            (patch_h, patch_w), depth_tensor, thermal_tensor, depth_tensor, temporal_tensor
        )

    def normalize_mask(mask):
        if len(mask.shape) == 4:
            mask = mask.squeeze(0)
        mask_min = mask.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        mask_max = mask.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
        return (mask - mask_min) / (mask_max - mask_min + 1e-6)

    geo_norm = normalize_mask(geo_only)
    fusion_norm = normalize_mask(fusion_only)
    combined_recalc = 0.5 * geo_norm + 0.5 * fusion_norm
    combined_mask = combined_recalc.unsqueeze(0)

    if len(geo_only.shape) == 3:
        geo_row = geo_only[0, idx, :].reshape(patch_h, patch_w).cpu()
    elif len(geo_only.shape) == 4:
        geo_row = geo_only[0, 0, idx, :].reshape(patch_h, patch_w).cpu()
    else:
        raise ValueError(f"Unexpected geo_only shape: {geo_only.shape}")

    if len(fusion_only.shape) == 3:
        fusion_row = fusion_only[0, idx, :].reshape(patch_h, patch_w).cpu()
    elif len(fusion_only.shape) == 4:
        fusion_row = fusion_only[0, 0, idx, :].reshape(patch_h, patch_w).cpu()
    else:
        raise ValueError(f"Unexpected fusion_only shape: {fusion_only.shape}")

    if len(combined_mask.shape) == 3:
        combined_row = combined_mask[0, idx, :].reshape(patch_h, patch_w).cpu()
    elif len(combined_mask.shape) == 4:
        combined_row = combined_mask[0, 0, idx, :].reshape(patch_h, patch_w).cpu()
    else:
        raise ValueError(f"Unexpected combined_mask shape: {combined_mask.shape}")

    msc_map = msc_output[0, 0, :, :].cpu()

    def normalize(x):
        x = x - x.min()
        if x.max() > 0:
            x = x / x.max()
        return 255 * x

    geo_vis = normalize(geo_row)
    fusion_vis = normalize(fusion_row)
    combined_vis = normalize(combined_row)
    msc_vis = normalize(msc_map)

    def create_heatmap_overlay(img, mask_tensor, title=None, highlight_x=None, highlight_y=None):
        mask_np = mask_tensor.numpy()
        mask_np = cv2.resize(mask_np, dsize=(W, H), interpolation=cv2.INTER_LINEAR)
        heatmap = cv2.applyColorMap((mask_np).astype(np.uint8), cv2.COLORMAP_JET)
        result = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)
        if highlight_x is not None and highlight_y is not None:
            result = draw_highlight_star(result, highlight_x, highlight_y, size=25, color=hex_to_bgr("#6f2dbd"))
        if title:
            cv2.putText(result, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return result

    img_geo_text = create_heatmap_overlay(rgb_img.copy(), geo_vis, "Geo Prior Only", x, y)
    img_fusion_text = create_heatmap_overlay(rgb_img.copy(), fusion_vis, "MSC Only", x, y)
    img_combined_text = create_heatmap_overlay(rgb_img.copy(), combined_vis, "Combined", x, y)
    img_msc_text = create_heatmap_overlay(rgb_img.copy(), msc_vis, "MSC Feature Map", x, y)

    img_geo = create_heatmap_overlay(rgb_img.copy(), geo_vis, None, x, y)
    img_fusion = create_heatmap_overlay(rgb_img.copy(), fusion_vis, None, x, y)
    img_combined = create_heatmap_overlay(rgb_img.copy(), combined_vis, None, x, y)
    img_msc = create_heatmap_overlay(rgb_img.copy(), msc_vis, None, None, None)

    os.makedirs(output_dir, exist_ok=True)

    top_row = np.hstack([img_geo_text, img_fusion_text])
    bottom_row = np.hstack([img_combined_text, img_msc_text])
    result_combined = np.vstack([top_row, bottom_row])
    cv2.imwrite(os.path.join(output_dir, "comparison_with_text.png"), result_combined)

    cv2.imwrite(os.path.join(output_dir, "geo_prior_only.png"), img_geo)
    cv2.imwrite(os.path.join(output_dir, "msc_only.png"), img_fusion)
    cv2.imwrite(os.path.join(output_dir, "combined.png"), img_combined)
    cv2.imwrite(os.path.join(output_dir, "msc_feature_map.png"), img_msc)

    print(f"Saved to {output_dir}:")
    print("  - comparison_with_text.png")
    print("  - geo_prior_only.png")
    print("  - msc_only.png")
    print("  - combined.png")
    print("  - msc_feature_map.png")

    return img_geo, img_fusion, img_combined, img_msc


def main():
    parser = argparse.ArgumentParser(description="Compare Geo Prior vs MSC Prior")
    parser.add_argument(
        "--rgb",
        type=str,
        default="/DATA/was/yolov8/datasets/VT-VOD/VOC2007/images/L2/RGB/frame0.jpg",
        help="Path to RGB image",
    )
    parser.add_argument(
        "--depth",
        type=str,
        default="/DATA/was/yolov8/datasets/VT-VOD/VOC2007/images/L2/RGB/frame0.jpg",
        help="Path to depth image",
    )
    parser.add_argument(
        "--thermal",
        type=str,
        default="/DATA/was/yolov8/datasets/VT-VOD/VOC2007/images/L2/RGB/frame0.jpg",
        help="Path to thermal image",
    )
    parser.add_argument(
        "--weight", type=str, default="/DATA/was/ultralytics-main/best-m.pt", help="Path to trained weights (.pt)"
    )
    parser.add_argument("--output_dir", type=str, default="./vis_output", help="Output directory")
    parser.add_argument("--x", type=int, default=110, help="X coordinate to highlight")
    parser.add_argument("--y", type=int, default=280, help="Y coordinate to highlight")
    args = parser.parse_args()

    visualize_prior_comparison(
        RGB_path=args.rgb,
        Depth_path=args.depth,
        Thermal_path=args.thermal,
        weight_path=args.weight,
        x=args.x,
        y=args.y,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
