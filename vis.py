import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GeoPrior(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, initial_value=2, heads_range=6):
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.initial_value = initial_value
        self.heads_range = heads_range
        self.num_heads = num_heads
        decay = torch.log(
            1 - 2 ** (-initial_value - heads_range * torch.arange(num_heads, dtype=torch.float) / num_heads)
        )
        self.temp_decay = torch.log(
            1 - 2 ** (-initial_value - heads_range * torch.arange(num_heads, dtype=torch.float) / num_heads)
        )
        self.register_buffer("angle", angle)
        self.register_buffer("decay", decay)
        self.temp_scale = nn.Parameter(torch.tensor(1.0), requires_grad=True)

    def generate_temperature_prior(self, H: int, W: int, thermal_map, temp_sigma=5.0):
        """生成基于温度相似性的先验（纯温度，不含空间信息）.

        Args:
            H, W: 输出特征图的高度和宽度
            thermal_map: 热图像，形状 (B, 1, H_original, W_original) 或 (B, C, H, W)
            temp_sigma: 高斯核宽度，控制温差敏感度（值越小，对温差越敏感）

        Returns:
            temp_prior: 温度相似性矩阵，形状 (B, num_heads, H*W, H*W)，范围 (0,1].
        """
        B, _, H_, W_ = thermal_map.shape
        # 确保输入为单通道
        if thermal_map.shape[1] != 1:
            thermal_map = thermal_map[:, 0:1, :, :]
        # 缩放到目标尺寸
        thermal_map = F.interpolate(thermal_map, size=(H, W), mode="bilinear", align_corners=False)

        # 归一化温度值到 [0, 1]
        t_min = thermal_map.min()
        t_max = thermal_map.max()
        thermal_map = (thermal_map - t_min) / (t_max - t_min + 1e-6)

        # 展平并计算温度差矩阵
        temp_flat = thermal_map.reshape(B, H * W, 1)  # (B, N, 1)
        temp_diff = torch.abs(temp_flat - temp_flat.transpose(1, 2))  # (B, N, N)

        # 温度相似度：高斯核
        temp_sim = torch.exp(-temp_diff / temp_sigma)  # (B, N, N)

        # 扩展头维度
        temp_prior = temp_sim.unsqueeze(1)  # (B, 1, N, N)
        if hasattr(self, "num_heads"):
            temp_prior = temp_prior.repeat(1, self.num_heads, 1, 1)  # (B, num_heads, N, N)

        return temp_prior

    def generate_pos_decay(self, H: int, W: int):
        index_h = torch.arange(H).to(self.decay)
        index_w = torch.arange(W).to(self.decay)
        grid = torch.meshgrid([index_h, index_w])
        grid = torch.stack(grid, dim=-1).reshape(H * W, 2)
        mask = grid[:, None, :] - grid[None, :, :]
        mask = (mask.abs()).sum(dim=-1)
        return mask

    def generate_2d_depth_decay(self, H: int, W: int, depth_grid):
        B, _, H, W = depth_grid.shape
        grid_d = depth_grid.reshape(B, H * W, 1)
        mask_d = grid_d[:, :, None, :] - grid_d[:, None, :, :]
        mask_d = (mask_d.abs()).sum(dim=-1)
        mask_d = mask_d.unsqueeze(1)
        return mask_d

    def forward(self, slen, depth_map, type):
        depth_map = F.interpolate(depth_map, size=slen, mode="bilinear", align_corners=False)
        depth_map = depth_map.float()
        index = torch.arange(slen[0] * slen[1]).to(self.decay)
        sin = torch.sin(index[:, None] * self.angle[None, :])
        sin = sin.reshape(slen[0], slen[1], -1)
        cos = torch.cos(index[:, None] * self.angle[None, :])
        cos = cos.reshape(slen[0], slen[1], -1)
        mask_1 = self.generate_pos_decay(slen[0], slen[1])
        if type == "depth":
            mask_d = self.generate_2d_depth_decay(slen[0], slen[1], depth_map)
        else:
            mask_d = self.generate_temperature_prior(slen[0], slen[1], depth_map)
        mask = mask_d
        mask_sum = (0.5 * mask_1.cpu() + 0.5 * mask) * self.decay[:, None, None].cpu()

        return (sin, cos), mask, mask_1, mask_sum


def create_colorbar_from_colormap(height, width=40, colormap=cv2.COLORMAP_HSV, flip=False):

    gradient = np.linspace(0, 255, height, dtype=np.uint8).reshape(height, 1)
    gradient = np.repeat(gradient, width, axis=1)

    if flip:
        gradient = 255 - gradient

    colorbar = cv2.applyColorMap(gradient, colormap)
    return colorbar


def attach_colorbar(
    image,
    colorbar,
    position="right",
    label_low="Low",
    label_high="High",
    font_scale=0.6,
    font_color=(255, 255, 255),
    thickness=1,
):

    h_img, w_img = image.shape[:2]
    h_bar, w_bar = colorbar.shape[:2]

    if position == "right":
        if h_bar != h_img:
            colorbar = cv2.resize(colorbar, (w_bar, h_img))
        combined = np.hstack([image, colorbar])

        cv2.putText(
            combined, label_low, (w_img + 5, h_img - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_color, thickness
        )
        cv2.putText(combined, label_high, (w_img + 5, 25), cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_color, thickness)

        cv2.arrowedLine(
            combined, (w_img + w_bar // 2, 30), (w_img + w_bar // 2, h_img - 30), font_color, 1, tipLength=0.02
        )
    elif position == "bottom":
        if w_bar != w_img:
            colorbar = cv2.resize(colorbar, (w_img, w_bar))
        combined = np.vstack([image, colorbar])

        cv2.putText(
            combined, label_low, (10, h_img + w_bar - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_color, thickness
        )
        cv2.putText(
            combined,
            label_high,
            (w_img - 60, h_img + w_bar - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            font_color,
            thickness,
        )
        cv2.arrowedLine(
            combined, (30, h_img + w_bar // 2), (w_img - 30, h_img + w_bar // 2), font_color, 1, tipLength=0.02
        )
    else:
        raise ValueError("position must be 'right' or 'bottom'")

    return combined


def draw_highlight_star(image, x, y, size=30, color=(23, 115, 234)):  # BGR: #ea7317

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


def fangda(mask, in_size=(480 // 20, 640 // 20), out_size=(480, 640)):
    new_mask = torch.zeros(out_size)
    ratio_h, ratio_w = out_size[0] // in_size[0], out_size[1] // in_size[1]
    for i in range(in_size[0]):
        for j in range(in_size[1]):
            new_mask[i * ratio_h : (i + 1) * ratio_h, j * ratio_w : (j + 1) * ratio_w] = mask[i, j]
    return new_mask


def put_mask(image, mask, color_rgb=None, border_mask=False, color_temp="jet", num_c="", beta=2, fixed_num=None):
    mask = mask.numpy()
    image = cv2.resize(image, dsize=(640, 480), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, dsize=(640, 480), interpolation=cv2.INTER_LINEAR)
    if fixed_num is not None:
        mask = 1 - mask / 255
    else:
        mask = 1 - mask / np.max(mask)
    heatmap = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    result = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
    return np.array(result)


def hex_to_bgr(hex_color):
    """将 HEX 颜色字符串转换为 BGR 元组 支持格式: "#RRGGBB" 或 "RRGGBB" 或 "#RGB" -> "RRGGBB".
    """
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join([c * 2 for c in hex_color])  # RGB -> RRGGBB
    if len(hex_color) != 6:
        raise ValueError(f"Invalid HEX color: {hex_color}")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)  # BGR 顺序


def visualize_geometry_prior(RGB_path, Depth_path, index_list=None, cmap_list=None, x=0, y=0, type="depth"):
    if cmap_list is None:
        cmap_list = ["jet_r"]
    if index_list is None:
        index_list = [[584]]
    H = 480 // 20
    W = 640 // 20
    index_num = int(x // 20) + int((y // 20 + 1) * 32)
    index_list = [[index_num]]

    grid_d = cv2.imread(Depth_path, -1)
    grid_d = np.mean(grid_d, axis=2)
    grid_d = cv2.resize(grid_d, dsize=(W, H), interpolation=cv2.INTER_LINEAR)
    grid_d = torch.tensor(grid_d).reshape(1, 1, H, W).cpu()

    respos = GeoPrior()
    with torch.no_grad():
        if type == "depth":
            (
                (sin, cos),
                depth_map,
                mask_1,
                mask_sum,
            ) = respos((H, W), grid_d, type)
        else:
            (
                (_sin, _cos),
                depth_map,
                mask_1,
                mask_sum,
            ) = respos((H, W), grid_d, type)

    img = cv2.imread(RGB_path)
    img = cv2.resize(img, dsize=(640, 480), interpolation=cv2.INTER_LINEAR)

    # 只使用第一个索引
    i = index_list[0][0]
    temp_mask_d = depth_map[0, 0, i, :].reshape(H, W).cpu()
    temp_mask = mask_1[i, :].reshape(H, W).cpu()
    temp_mask_sum = mask_sum[0, 0, i, :].reshape(H, W).cpu()

    # 归一化并转换为图像
    temp_mask_d = 255 * (temp_mask_d - torch.min(temp_mask_d)) / (torch.max(temp_mask_d) - torch.min(temp_mask_d))
    temp_mask = 255 * ((temp_mask - torch.min(temp_mask)) / (torch.max(temp_mask) - torch.min(temp_mask)))
    temp_mask_sum = 255 * (
        (temp_mask_sum - torch.min(temp_mask_sum)) / (torch.max(temp_mask_sum) - torch.min(temp_mask_sum))
    )
    gama = 0.5
    # 生成融合结果
    a3 = put_mask(img, fangda(gama * temp_mask + (1 - gama) * temp_mask_d), color_temp="jet")
    draw_highlight_star(a3, x, y, size=25, color=hex_to_bgr("#6f2dbd"))

    return a3.astype(np.uint8)


# ---------- 命令行脚本部分 ----------
def main():
    parser = argparse.ArgumentParser(description="Geometry Prior Visualization without GUI")
    parser.add_argument(
        "--rgb",
        type=str,
        default="/DATA/was/yolov8/datasets/VT-VOD/VOC2007/images/L2/RGB/frame0.jpg",
        help="Path to RGB image",
    )
    parser.add_argument(
        "--depth",
        type=str,
        default="/DATA/was/yolov8/datasets/VT-VOD/VOC2007/images/L2/Depth/frame0.png",
        help="Path to depth image",
    )
    parser.add_argument(
        "--thermal",
        type=str,
        default="/DATA/was/yolov8/datasets/VT-VOD/VOC2007/images/L2/T/frame0.jpg",
        help="Path to thermal image",
    )
    parser.add_argument(
        "--output", type=str, default="/DATA/was/ultralytics-main/visoutput/", help="Output path for result image"
    )
    parser.add_argument("--x", type=int, default=480, help="X coordinate (0-640)")
    parser.add_argument("--y", type=int, default=320, help="Y coordinate (0-480)")
    args = parser.parse_args()

    output_path = args.output
    if output_path.endswith(("/", "\\")) or os.path.isdir(output_path):
        os.makedirs(output_path, exist_ok=True)
        output_path_d = os.path.join(output_path, "vis_depth.png")
        output_path_t = os.path.join(output_path, "vis_thermal.png")
        print(f"Output is a directory, saving to {output_path}")
    else:
        # 确保输出文件的目录存在
        out_dir_d = os.path.dirname(output_path_d)
        out_dir_t = os.path.dirname(output_path_t)
        if out_dir_d and not os.path.exists(out_dir_d):
            os.makedirs(out_dir_d, exist_ok=True)
        if out_dir_t and not os.path.exists(out_dir_t):
            os.makedirs(out_dir_t, exist_ok=True)

    if not os.path.exists(args.rgb):
        print(f"Error: RGB image not found at {args.rgb}")
        return
    if not os.path.exists(args.depth):
        print(f"Error: Depth image not found at {args.depth}")
        return
    if not os.path.exists(args.thermal):
        print(f"Error: Thermal image not found at {args.depth}")
        return

    result_d = visualize_geometry_prior(args.rgb, args.depth, x=args.x, y=args.y, type="depth")
    result_t = visualize_geometry_prior(args.rgb, args.thermal, x=args.x, y=args.y, type="depth")

    if result_d is None:
        print("Error: visualization returned None")
        return

    success_d = cv2.imwrite(output_path_d, result_d)
    cv2.imwrite(output_path_t, result_t)

    if success_d:
        print(f"Result saved to {output_path}")
    else:
        print(f"Failed to save to {output_path}")


if __name__ == "__main__":
    main()
