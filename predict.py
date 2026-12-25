r"""
第六次课程任务 - 真实犬种单张图片交互检测脚本
用法：
  1. 弹窗选图：运行 `.venv\Scripts\python.exe predict.py`
  2. 命令行传图：运行 `.venv\Scripts\python.exe predict.py 图片路径`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_and_test import (
    BASE_DIR,
    CLASS_CN_MAP,
    CLASS_NAMES,
    MODEL_PATH,
    DogBreedHead,
    build_feature_extractor,
)


def load_inference_engine():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"未找到模型权重文件：{MODEL_PATH}\n请先运行 `.venv\\Scripts\\python.exe train_and_test.py` 完成训练。"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, preprocess = build_feature_extractor(device)
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    head = DogBreedHead(in_dim=ckpt["in_dim"], num_classes=len(ckpt["class_names"])).to(device)
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    return backbone, preprocess, head, device


@torch.no_grad()
def predict_pil_image(img: Image.Image, backbone, preprocess, head, device) -> tuple[str, str, float, np.ndarray]:
    x = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
    feat = backbone(x)
    logits = head(feat)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_id = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_id]
    pred_cn = CLASS_CN_MAP[pred_label]
    return pred_label, pred_cn, float(probs[pred_id]), probs


def format_result(img_path: Path, pred_label: str, pred_cn: str, confidence: float, probs: np.ndarray) -> str:
    lines = [
        "================ 真实犬种单图检测结果 ================",
        f"检测图片：{img_path}",
        f"识别犬种：{pred_cn} ({pred_label})",
        f"置信度  ：{confidence * 100:.2f}%",
        "",
        "【各犬种预测概率】",
    ]
    for i, cname in enumerate(CLASS_NAMES):
        bar = "#" * int(round(float(probs[i]) * 20))
        lines.append(f"  - {CLASS_CN_MAP[cname]:<6} ({cname:<16}): {probs[i] * 100:6.2f}%  {bar}")
    return "\n".join(lines)


def pick_image_gui() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        initial_dir = BASE_DIR / "网络测试图片"
        selected = filedialog.askopenfilename(
            title="选择要检测的狗狗照片",
            initialdir=str(initial_dir if initial_dir.exists() else BASE_DIR),
            filetypes=[("图片文件", "*.jpg;*.jpeg;*.png;*.webp;*.bmp"), ("所有文件", "*.*")],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        raw = input("请输入要检测的狗狗照片完整路径（直接回车退出）：").strip().strip('"')
        return Path(raw) if raw else None


def show_popup_if_gui(title: str, message: str) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        messagebox.showinfo(title, message)
        root.destroy()
    except Exception:
        pass


def main() -> None:
    backbone, preprocess, head, device = load_inference_engine()

    use_gui = len(sys.argv) < 2
    if use_gui:
        img_path = pick_image_gui()
        if img_path is None:
            print("已取消选择图片。")
            return
    else:
        img_path = Path(sys.argv[1]).expanduser()

    if not img_path.exists():
        print(f"错误：找不到图片文件 -> {img_path}")
        sys.exit(1)

    img = Image.open(img_path)
    pred_label, pred_cn, confidence, probs = predict_pil_image(img, backbone, preprocess, head, device)
    report = format_result(img_path, pred_label, pred_cn, confidence, probs)
    print(report)

    if use_gui:
        show_popup_if_gui("真实犬种识别结果", report)


if __name__ == "__main__":
    main()
