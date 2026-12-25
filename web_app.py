r"""
第六次课程任务 - 毛孩子图鉴 · 真实犬种模式识别交互实验室（大优化版）
启动方式：
  双击 `启动网页检测.bat`，或运行 `.venv\Scripts\python.exe web_app.py`
核心亮点：
  1. 真实 ResNet18 迁移学习推理 + 实时类激活热力图（CAM）可解释性可视化
  2. 支持点击选图、批量多图拖拽、Ctrl+V 粘贴剪贴板、摄像头现场拍犬
  3. 3D 倾角拍立得相框 + 和纸胶带 + 美术纸肌理 + 纪念卡 PNG 一键导出
  4. 三大视图：拍照识犬 / 10 大犬种杂志图鉴 / 测试集评估成绩单 & 10x10 热力混淆矩阵
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import random
import socket
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch
from PIL import Image
from torchvision import models
from torchvision.models import ResNet18_Weights

from predict import load_inference_engine
from train_and_test import BASE_DIR, CLASS_CN_MAP, CLASS_NAMES, DATASET_DIR

BREED_META = {
    "husky": {
        "cn": "哈士奇",
        "vibe": "🐺 帅气拆家小能手",
        "desc": "西伯利亚雪橇犬：常见双色被毛、三角立耳与冰蓝/棕色杏仁眼，额头常带火焰或三火纹路。",
        "cue": "辨识要点：尖立三角耳 + 狼系面部花纹 + 蓬松双层毛",
        "traits": [5, 4, 4],
    },
    "pembroke": {
        "cn": "柯基犬",
        "vibe": "🦊 短腿元气小电臀",
        "desc": "彭布罗克威尔士柯基犬：标志性大立耳、长身短腿、狐狸脸与圆润毛茸茸的柯基臀。",
        "cue": "辨识要点：超大竖立圆尖耳 + 黄白/三色短腿长身",
        "traits": [4, 5, 5],
    },
    "golden_retriever": {
        "cn": "金毛寻回犬",
        "vibe": "☀️ 治愈系暖男大金毛",
        "desc": "金毛寻回犬：温暖金色波浪长毛、柔软垂耳、宽阔前额与天生爱笑的温柔眼神。",
        "cue": "辨识要点：金黄色长羽状毛发 + 温润宽嘴 + 中大垂耳",
        "traits": [4, 5, 5],
    },
    "pug": {
        "cn": "巴哥犬",
        "vibe": "🥟 憨萌褶皱小可爱",
        "desc": "巴哥犬：标志性扁平黑面罩、额头深褶皱、大而圆的黑眼睛与敦实紧凑的短毛体型。",
        "cue": "辨识要点：扁脸黑面罩 + 额头褶皱 + 圆鼓大眼",
        "traits": [2, 5, 3],
    },
    "beagle": {
        "cn": "比格犬",
        "vibe": "🐰 大耳元气小猎犬",
        "desc": "比格犬（米格鲁猎兔犬）：经典黑棕白三色短毛、宽大下垂的柔软长耳与无辜柔和眼神。",
        "cue": "辨识要点：黑棕白三色短毛 + 宽大圆弧垂耳",
        "traits": [5, 5, 4],
    },
    "samoyed": {
        "cn": "萨摩耶",
        "vibe": "☁️ 软萌微笑天使",
        "desc": "萨摩耶犬：纯白厚实蓬松双层被毛、黑亮鼻尖与嘴角微微上扬的标志性“微笑”。",
        "cue": "辨识要点：通体纯白蓬松长毛 + 黑眼黑鼻 + 上扬微笑嘴角",
        "traits": [4, 5, 4],
    },
    "pomeranian": {
        "cn": "博美犬",
        "vibe": "🧸 蓬松行走小毛球",
        "desc": "博美犬：小巧轻盈体型、如蒲公英般蓬松竖立的围脖长毛、小巧尖耳与精致狐狸脸。",
        "cue": "辨识要点：超蓬松球状围脖毛 + 小尖耳 + 精致短吻",
        "traits": [4, 4, 4],
    },
    "chihuahua": {
        "cn": "吉娃娃",
        "vibe": "👀 大眼机灵小精灵",
        "desc": "吉娃娃：超小型犬、圆润苹果头、比例极大的圆亮眼睛与高高竖起的超大耳朵。",
        "cue": "辨识要点：圆苹果头 + 大圆眼 + 硕大外展立耳",
        "traits": [3, 4, 4],
    },
    "poodle": {
        "cn": "贵宾犬",
        "vibe": "🐩 聪明卷毛小甜豆",
        "desc": "贵宾犬（泰迪）：标志性浓密卷曲毛发、圆圆泰迪熊轮廓、下垂卷毛耳与机敏表情。",
        "cue": "辨识要点：高密度自然卷毛 + 圆润吻部 + 蓬松垂耳",
        "traits": [4, 5, 5],
    },
    "labrador": {
        "cn": "拉布拉多",
        "vibe": "💛 温柔忠厚好伙伴",
        "desc": "拉布拉多寻回犬：短而致密防水平毛（黄/黑/巧克力色）、宽阔头骨与水獭状粗尾。",
        "cue": "辨识要点：短平致密被毛 + 宽大平头 + 三角垂耳",
        "traits": [5, 5, 5],
    },
}


def load_test_records() -> list[dict[str, str]]:
    csv_path = DATASET_DIR / "test_labels.csv"
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_evaluation_summary() -> dict:
    pred_csv = BASE_DIR / "test_predictions.csv"
    if not pred_csv.exists():
        return {"total": 0, "correct": 0, "accuracy": 0.0, "per_class": [], "confusion_matrix": []}
    with pred_csv.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    n = len(CLASS_NAMES)
    idx_map = {c: i for i, c in enumerate(CLASS_NAMES)}
    cm = [[0] * n for _ in range(n)]
    correct = 0
    for r in rows:
        t = idx_map.get(r.get("true_label", ""))
        p = idx_map.get(r.get("pred_label", ""))
        if t is not None and p is not None:
            cm[t][p] += 1
            if t == p:
                correct += 1

    # 为每个犬种挑一张高置信度正确识别的代表照片用于「犬种图鉴」
    rep_photo: dict[str, str] = {}
    for r in rows:
        lbl = r.get("true_label", "")
        if lbl in idx_map and r.get("is_correct") == "正确" and lbl not in rep_photo:
            rep_photo[lbl] = r.get("filepath", "")

    total = len(rows)
    per_class = []
    for i, cname in enumerate(CLASS_NAMES):
        cls_total = sum(cm[i])
        cls_ok = cm[i][i]
        meta = BREED_META[cname]
        per_class.append(
            {
                "label": cname,
                "label_cn": CLASS_CN_MAP[cname],
                "vibe": meta["vibe"],
                "desc": meta["desc"],
                "cue": meta["cue"],
                "traits": meta["traits"],
                "rep_filepath": rep_photo.get(cname, ""),
                "correct": cls_ok,
                "total": cls_total,
                "accuracy": round(cls_ok / cls_total * 100.0, 2) if cls_total else 0.0,
            }
        )

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total * 100.0, 2) if total else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_names": CLASS_NAMES,
        "class_cn_list": [CLASS_CN_MAP[c] for c in CLASS_NAMES],
    }


def load_pca_data() -> dict:
    pca_path = BASE_DIR / "test_embeddings_2d.json"
    if not pca_path.exists():
        return {"pc1_var": 0.0, "pc2_var": 0.0, "points": []}
    return json.loads(pca_path.read_text(encoding="utf-8"))


def load_error_cases() -> list[dict[str, str]]:
    pred_csv = BASE_DIR / "test_predictions.csv"
    if not pred_csv.exists():
        return []
    with pred_csv.open("r", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("is_correct") == "错误"]


print("正在加载 ResNet18 犬种识别模型（含 CAM 注意力热力图引擎）...")
BACKBONE, PREPROCESS, HEAD, DEVICE = load_inference_engine()
TEST_RECORDS = load_test_records()
EVAL_SUMMARY = load_evaluation_summary()
PCA_DATA = load_pca_data()
ERROR_CASES = load_error_cases()

# 加载原生 ImageNet-1K 分类头，用于「是否为狗狗」的前置门控（ImageNet 索引 151~268 为全部 118 种犬类）
_IMAGENET_WEIGHTS = ResNet18_Weights.DEFAULT
_IMAGENET_CATEGORIES: list[str] = list(_IMAGENET_WEIGHTS.meta["categories"])
_IMAGENET_FC = models.resnet18(weights=_IMAGENET_WEIGHTS).fc.eval().to(DEVICE)
for _p in _IMAGENET_FC.parameters():
    _p.requires_grad = False
DOG_IMAGENET_START, DOG_IMAGENET_END = 151, 269
DOG_SCORE_THRESHOLD = 0.30

# 常见日常物体中文友好译名（用于非狗拦截时的趣味反认）
COMMON_OBJECT_CN = {
    "computer keyboard": "⌨️ 电脑键盘",
    "space bar": "⌨️ 键盘空格键",
    "typewriter keyboard": "⌨️ 机械键盘",
    "laptop": "💻 笔记本电脑",
    "notebook": "💻 笔记本电脑",
    "desktop computer": "🖥️ 台式电脑",
    "monitor": "🖥️ 显示器",
    "screen": "🖥️ 电子屏幕",
    "mouse": "🖱️ 鼠标",
    "cellular telephone": "📱 智能手机",
    "iPod": "📱 数码设备",
    "coffee mug": "☕ 咖啡杯/马克杯",
    "cup": "☕ 水杯",
    "water bottle": "🧴 水瓶",
    "desk": "🪑 书桌/桌面",
    "dining table": "🪑 桌子",
    "folding chair": "🪑 椅子",
    "studio couch": "🛋️ 沙发",
    "backpack": "🎒 双肩背包",
    "sunglasses": "🕶️ 墨镜",
    "eyeglasses": "👓 眼镜",
    "ballpoint": "🖊️ 圆珠笔",
    "book jacket": "📚 书籍",
    "tabby": "🐱 狸花猫",
    "tiger cat": "🐱 虎斑猫",
    "Persian cat": "🐱 波斯猫",
    "Siamese cat": "🐱 暹罗猫",
    "Egyptian cat": "🐱 埃及猫",
    "remote control": "📺 遥控器",
    "television": "📺 电视机",
    "loudspeaker": "🔊 音箱",
    "headphone": "🎧 耳机",
    "watch": "⌚ 手表",
    "digital watch": "⌚ 电子表",
    "shoe": "👟 鞋子",
    "running shoe": "👟 运动鞋",
    "suit": "👔 人物/西装",
    "jersey": "👕 人物/T恤",
    "sweatshirt": "👕 人物/卫衣",
}


def format_imagenet_object(idx: int) -> str:
    en = _IMAGENET_CATEGORIES[idx] if 0 <= idx < len(_IMAGENET_CATEGORIES) else "unknown object"
    cn = COMMON_OBJECT_CN.get(en)
    return f"{cn} ({en})" if cn else f"📦 {en}"

# 提取 ResNet18 卷积特征主干（到 layer4）用于实时计算类激活热力图 CAM
CONV_STEM = torch.nn.Sequential(
    BACKBONE.conv1,
    BACKBONE.bn1,
    BACKBONE.relu,
    BACKBONE.maxpool,
    BACKBONE.layer1,
    BACKBONE.layer2,
    BACKBONE.layer3,
    BACKBONE.layer4,
).eval().to(DEVICE)


def colorize_cam_rgba(cam_01: np.ndarray) -> Image.Image:
    """将 [0, 1] 归一化热力图映射为暖日落渐变 RGBA 透明叠加层（低响应区域透明，高响应暖金→珊瑚红）。"""
    h, w = cam_01.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # 柔和非线性增强高响应区域
    v = np.clip((cam_01 - 0.18) / 0.82, 0.0, 1.0) ** 1.15

    # 色带：低(暖黄 255,215,90) -> 中(珊瑚橙 255,107,65) -> 高(玫红 225,29,95)
    r = np.where(v < 0.5, 255, 255 - (v - 0.5) * 2.0 * 30)
    g = np.where(v < 0.5, 215 - (v * 2.0) * 108, 107 - (v - 0.5) * 2.0 * 78)
    b = np.where(v < 0.5, 90 - (v * 2.0) * 25, 65 + (v - 0.5) * 2.0 * 30)
    a = v * 175.0

    rgba[..., 0] = np.clip(r, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(g, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(b, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


@torch.no_grad()
def run_prediction(img: Image.Image) -> dict:
    t0 = time.perf_counter()
    rgb = img.convert("RGB")
    w, h = rgb.size
    x = PREPROCESS(rgb).unsqueeze(0).to(DEVICE)

    fmap = CONV_STEM(x)  # (1, 512, 7, 7)
    pooled = torch.flatten(BACKBONE.avgpool(fmap), 1)  # (1, 512)
    # 1) ImageNet-1K 含狗门控概率（检测是否为真狗，过滤键盘/水杯/人脸等非狗物体）
    inet_probs = torch.softmax(_IMAGENET_FC(pooled), dim=1)[0]
    dog_score = float(inet_probs[DOG_IMAGENET_START:DOG_IMAGENET_END].sum().item())
    top_inet_id = int(torch.argmax(inet_probs).item())
    top_inet_label = format_imagenet_object(top_inet_id)
    is_dog = dog_score >= DOG_SCORE_THRESHOLD

    # 2) 10 大犬种细粒度分类
    logits = HEAD(pooled)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_id = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_id]

    # 计算类激活热力图（CAM）：结合 LayerNorm 缩放权重与分类头对应类别权重
    ln_w = HEAD.net[0].weight.detach()
    cls_w = HEAD.net[2].weight[pred_id].detach()
    weights = (ln_w * cls_w).view(1, -1, 1, 1)
    cam = torch.sum(weights * fmap, dim=1)[0].cpu().numpy()
    cam = np.maximum(cam, 0.0)
    if cam.max() > 1e-6:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    # 上采样并编码为透明叠加 PNG（与前端 object-fit:cover 居中正方形预览严格对齐）
    cam_img = Image.fromarray((cam * 255).astype(np.uint8), mode="L").resize((256, 256), Image.Resampling.BICUBIC)
    cam_rgba = colorize_cam_rgba(np.asarray(cam_img, dtype=np.float32) / 255.0)
    buf = io.BytesIO()
    cam_rgba.save(buf, format="PNG")
    heatmap_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    meta = BREED_META[pred_label]
    return {
        "is_dog": is_dog,
        "dog_score": round(dog_score * 100.0, 2),
        "detected_object": top_inet_label,
        "pred_label": pred_label,
        "pred_label_cn": CLASS_CN_MAP[pred_label],
        "vibe": meta["vibe"],
        "description": meta["desc"],
        "cue": meta["cue"],
        "traits": meta["traits"],
        "confidence": round(float(probs[pred_id]) * 100.0, 2),
        "elapsed_ms": elapsed_ms,
        "image_size": f"{w}×{h}",
        "heatmap_data": heatmap_b64,
        "probabilities": [
            {
                "label": cname,
                "label_cn": CLASS_CN_MAP[cname],
                "prob": round(float(probs[i]) * 100.0, 2),
            }
            for i, cname in enumerate(CLASS_NAMES)
        ],
    }


@torch.no_grad()
def run_compare(img_a: Image.Image, img_b: Image.Image) -> dict:
    """提取两张图的 512 维深度特征并计算余弦相似度与各自预测结果。"""
    res_a = run_prediction(img_a)
    res_b = run_prediction(img_b)
    xa = PREPROCESS(img_a.convert("RGB")).unsqueeze(0).to(DEVICE)
    xb = PREPROCESS(img_b.convert("RGB")).unsqueeze(0).to(DEVICE)
    fa = torch.flatten(BACKBONE.avgpool(CONV_STEM(xa)), 1)[0]
    fb = torch.flatten(BACKBONE.avgpool(CONV_STEM(xb)), 1)[0]
    cos = float(torch.nn.functional.cosine_similarity(fa.unsqueeze(0), fb.unsqueeze(0)).item())
    sim_pct = round(max(0.0, min(1.0, cos)) * 100.0, 2)
    same_breed = res_a["pred_label"] == res_b["pred_label"]
    if sim_pct >= 72:
        verdict = "高度相似：两张照片在 512 维深度特征空间距离很近，视觉轮廓与毛色特征高度一致！"
    elif sim_pct >= 48:
        verdict = "中等相似：存在部分共同体态或局部特征（如耳型或毛色），但整体品种特征有区分。"
    else:
        verdict = "差异显著：两张照片在特征空间相距较远，属于视觉特征截然不同的犬种。"
    return {
        "similarity": sim_pct,
        "same_breed": same_breed and res_a["is_dog"] and res_b["is_dog"],
        "verdict": verdict,
        "a": {
            "is_dog": res_a["is_dog"],
            "detected_object": res_a["detected_object"],
            "pred_label": res_a["pred_label"],
            "pred_label_cn": res_a["pred_label_cn"],
            "vibe": res_a["vibe"],
            "confidence": res_a["confidence"],
        },
        "b": {
            "is_dog": res_b["is_dog"],
            "detected_object": res_b["detected_object"],
            "pred_label": res_b["pred_label"],
            "pred_label_cn": res_b["pred_label_cn"],
            "vibe": res_b["vibe"],
            "confidence": res_b["confidence"],
        },
    }


def build_html_page() -> str:
    badge = f"{EVAL_SUMMARY['accuracy']:.2f}% ({EVAL_SUMMARY['correct']}/{EVAL_SUMMARY['total']})"
    return HTML_TEMPLATE.replace("__ACCURACY_BADGE__", badge)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>毛孩子图鉴 · 真实犬种模式识别实验室</title>
  <style>
    :root {
      --bg: #fdf8f2;
      --blob-1: rgba(255, 166, 115, 0.30);
      --blob-2: rgba(255, 214, 112, 0.32);
      --blob-3: rgba(167, 224, 196, 0.28);
      --blob-4: rgba(244, 172, 200, 0.24);
      --card: rgba(255, 255, 255, 0.85);
      --card-solid: #ffffff;
      --soft: #fbf5ec;
      --ink: #2b211a;
      --ink-2: #5c4b3e;
      --muted: #8c7a6b;
      --line: rgba(92, 75, 62, 0.11);
      --accent: #f06d43;
      --accent-2: #f59e0b;
      --accent-soft: rgba(240, 109, 67, 0.11);
      --mint: #2f9e66;
      --mint-soft: rgba(47, 158, 102, 0.13);
      --warn: #c27803;
      --warn-soft: rgba(245, 158, 11, 0.16);
      --rose: #d94662;
      --rose-soft: rgba(217, 70, 98, 0.13);
      --shadow: 0 18px 42px rgba(92, 64, 40, 0.08), 0 3px 10px rgba(92, 64, 40, 0.04);
      --polaroid-shadow: 0 16px 34px rgba(72, 48, 28, 0.13), 0 2px 6px rgba(72, 48, 28, 0.06);
    }
    [data-theme="matcha"] {
      --bg: #f4f8f3;
      --blob-1: rgba(134, 212, 160, 0.30);
      --blob-2: rgba(212, 232, 146, 0.32);
      --blob-3: rgba(125, 211, 198, 0.26);
      --blob-4: rgba(250, 214, 152, 0.22);
      --card: rgba(255, 255, 255, 0.86);
      --card-solid: #ffffff;
      --soft: #eef5ee;
      --ink: #1b2a21;
      --ink-2: #3c5446;
      --muted: #688072;
      --line: rgba(27, 42, 33, 0.10);
      --accent: #2e8b57;
      --accent-2: #65a30d;
      --accent-soft: rgba(46, 139, 87, 0.11);
    }
    [data-theme="aurora"] {
      --bg: #f4f5fc;
      --blob-1: rgba(129, 140, 248, 0.28);
      --blob-2: rgba(192, 132, 252, 0.26);
      --blob-3: rgba(56, 189, 248, 0.24);
      --blob-4: rgba(244, 114, 182, 0.20);
      --card: rgba(255, 255, 255, 0.85);
      --card-solid: #ffffff;
      --soft: #eff2fb;
      --ink: #16182c;
      --ink-2: #3b4062;
      --muted: #6c7293;
      --line: rgba(22, 24, 44, 0.10);
      --accent: #5b5be6;
      --accent-2: #a855f7;
      --accent-soft: rgba(91, 91, 230, 0.11);
    }
    [data-theme="dark"] {
      --bg: #181412;
      --blob-1: rgba(240, 109, 67, 0.22);
      --blob-2: rgba(245, 158, 11, 0.17);
      --blob-3: rgba(52, 211, 153, 0.13);
      --blob-4: rgba(244, 114, 182, 0.15);
      --card: rgba(34, 28, 25, 0.82);
      --card-solid: #26201d;
      --soft: rgba(48, 40, 35, 0.72);
      --ink: #fdf6ee;
      --ink-2: #d8c8b8;
      --muted: #9e8d7e;
      --line: rgba(253, 246, 238, 0.11);
      --accent: #ff845c;
      --accent-2: #fbbf24;
      --accent-soft: rgba(255, 132, 92, 0.18);
      --mint: #5eead4;
      --mint-soft: rgba(94, 234, 212, 0.15);
      --warn: #fcd34d;
      --warn-soft: rgba(252, 211, 77, 0.16);
      --rose: #fda4af;
      --rose-soft: rgba(253, 164, 175, 0.16);
      --shadow: 0 20px 44px rgba(0, 0, 0, 0.44);
      --polaroid-shadow: 0 18px 36px rgba(0, 0, 0, 0.48);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", system-ui, sans-serif;
      background: var(--bg);
      color: var(--ink);
      min-height: 100vh;
      overflow-x: hidden;
      transition: background 0.35s ease, color 0.35s ease;
      font-variant-numeric: tabular-nums;
    }

    /* 氛围柔光 + 美术纸肌理 */
    .ambient { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
    .paper-grain {
      position: fixed; inset: 0; z-index: 0; pointer-events: none; opacity: 0.04;
      background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
    }
    .blob { position: absolute; border-radius: 50%; filter: blur(68px); animation: floatBlob 18s ease-in-out infinite alternate; }
    .b1 { width: 420px; height: 420px; background: var(--blob-1); top: -110px; left: -90px; }
    .b2 { width: 380px; height: 380px; background: var(--blob-2); top: 10%; right: -80px; animation-delay: -5s; }
    .b3 { width: 440px; height: 440px; background: var(--blob-3); bottom: -140px; left: 18%; animation-delay: -9s; }
    .b4 { width: 340px; height: 340px; background: var(--blob-4); bottom: 12%; right: 14%; animation-delay: -13s; }
    @keyframes floatBlob {
      0% { transform: translate(0, 0) scale(1); }
      50% { transform: translate(28px, -22px) scale(1.08); }
      100% { transform: translate(-22px, 24px) scale(0.96); }
    }

    /* 轻点爪印涟漪 */
    .paw-ripple {
      position: fixed;
      pointer-events: none;
      z-index: 80;
      font-size: 18px;
      transform: translate(-50%, -50%) scale(0.5);
      animation: pawPop 0.75s cubic-bezier(.2,.8,.2,1) forwards;
    }
    @keyframes pawPop {
      0% { opacity: 0.7; transform: translate(-50%, -50%) scale(0.55) rotate(-12deg); }
      100% { opacity: 0; transform: translate(-50%, -84%) scale(1.25) rotate(12deg); }
    }

    .page { position: relative; z-index: 1; max-width: 1180px; margin: 0 auto; padding: 18px 20px 68px; }

    /* 悬浮胶囊顶栏 */
    .nav {
      position: sticky; top: 14px; z-index: 40;
      background: var(--card);
      backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 8px 10px 8px 16px;
      display: flex; align-items: center; justify-content: space-between;
      gap: 12px; flex-wrap: wrap;
      box-shadow: var(--shadow);
    }
    .logo { display: flex; align-items: center; gap: 10px; }
    .logo-badge {
      width: 38px; height: 38px; border-radius: 50%;
      background: linear-gradient(135deg, #ff7e54, #ffb649);
      color: #fff; display: grid; place-items: center; font-size: 19px;
      box-shadow: 0 6px 16px rgba(240, 109, 67, 0.35);
    }
    .logo b { font-size: 15.5px; letter-spacing: 0.3px; }
    .logo small { display: block; font-size: 11px; color: var(--muted); }

    .nav-switch {
      display: flex; background: var(--soft); border: 1px solid var(--line);
      border-radius: 999px; padding: 4px; gap: 4px; flex-wrap: wrap;
    }
    .tab-btn {
      border: none; background: transparent; color: var(--muted);
      font-size: 13px; font-weight: 700; padding: 7px 16px; border-radius: 999px;
      cursor: pointer; transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .tab-btn:hover { color: var(--ink); }
    .tab-btn.active {
      background: linear-gradient(135deg, #ff7e54, #f59e0b);
      color: #fff; box-shadow: 0 6px 14px rgba(240, 109, 67, 0.32);
    }
    .nav-right { display: flex; align-items: center; gap: 8px; }
    .acc-pill {
      font-size: 12px; font-weight: 700; padding: 6px 13px;
      border-radius: 999px; background: var(--mint-soft); color: var(--mint);
    }
    .theme-btn {
      width: 36px; height: 36px; border-radius: 50%;
      border: 1px solid var(--line); background: var(--soft); color: var(--ink);
      font-size: 16px; cursor: pointer; display: grid; place-items: center;
      transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .theme-btn:hover { transform: rotate(25deg) scale(1.08); }

    /* 画报标题区 + 流动犬种丝带 */
    .hero { text-align: center; padding: 30px 12px 18px; }
    .hero-eyebrow {
      display: inline-flex; align-items: center; gap: 7px;
      padding: 6px 15px; border-radius: 999px;
      background: var(--card); border: 1px solid var(--line);
      font-size: 12.5px; font-weight: 600; color: var(--ink-2);
      box-shadow: 0 4px 14px rgba(92, 64, 40, 0.05);
      margin-bottom: 12px;
    }
    .hero h1 {
      margin: 0 0 10px;
      font-size: clamp(28px, 4vw, 40px);
      font-weight: 900; letter-spacing: 0.6px; line-height: 1.2;
      background: linear-gradient(120deg, var(--ink) 25%, #e85d35 72%, #f59e0b 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero p { margin: 0 auto; max-width: 650px; color: var(--muted); font-size: 14px; line-height: 1.7; }

    .marquee-wrap {
      margin: 18px auto 22px;
      overflow: hidden;
      mask-image: linear-gradient(90deg, transparent, #000 8%, #000 92%, transparent);
      -webkit-mask-image: linear-gradient(90deg, transparent, #000 8%, #000 92%, transparent);
    }
    .marquee-track {
      display: flex;
      gap: 10px;
      width: max-content;
      animation: marqueeScroll 32s linear infinite;
    }
    .marquee-wrap:hover .marquee-track { animation-play-state: paused; }
    @keyframes marqueeScroll {
      from { transform: translateX(0); }
      to { transform: translateX(-50%); }
    }
    .ribbon-pill {
      border: 1px solid var(--line);
      background: var(--card);
      color: var(--ink-2);
      border-radius: 999px;
      padding: 6px 14px;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.2s ease;
    }
    .ribbon-pill:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-2px); }

    .panel { display: none; animation: panelIn 0.35s cubic-bezier(.2,.8,.2,1); }
    .panel.active { display: block; }
    @keyframes panelIn {
      from { opacity: 0; transform: translateY(12px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* 主舞台 */
    .studio {
      display: grid;
      grid-template-columns: 0.94fr 1.12fr;
      gap: 24px;
      align-items: stretch;
    }
    @media (max-width: 880px) { .studio { grid-template-columns: 1fr; } }

    .glass-card {
      background: var(--card);
      backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
      border: 1px solid var(--line);
      border-radius: 28px;
      padding: 26px;
      box-shadow: var(--shadow);
      position: relative;
    }

    /* 3D 拍立得相框 + 和纸胶带 + CAM 热力叠加 */
    .polaroid-stage {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      height: 100%; perspective: 1000px;
    }
    .polaroid-frame {
      width: 100%; max-width: 348px;
      background: var(--card-solid);
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 16px 16px 20px;
      box-shadow: var(--polaroid-shadow);
      transform: rotate(-1.2deg);
      transform-style: preserve-3d;
      transition: transform 0.22s ease-out, box-shadow 0.3s ease;
      cursor: pointer;
      position: relative;
    }
    .polaroid-frame::before {
      content: "";
      position: absolute; top: -12px; left: 50%;
      width: 98px; height: 24px;
      transform: translateX(-50%) rotate(-2.5deg);
      background: linear-gradient(90deg, rgba(255, 190, 120, 0.55), rgba(255, 145, 110, 0.48));
      border-left: 1px dashed rgba(255, 255, 255, 0.58);
      border-right: 1px dashed rgba(255, 255, 255, 0.58);
      backdrop-filter: blur(2px);
      border-radius: 3px;
      box-shadow: 0 2px 6px rgba(92, 64, 40, 0.12);
      pointer-events: none; z-index: 6;
    }
    .polaroid-sheen {
      position: absolute; inset: 0; border-radius: 24px; pointer-events: none;
      background: radial-gradient(circle at var(--mx, 50%) var(--my, 30%), rgba(255, 255, 255, 0.34), transparent 58%);
      opacity: 0; transition: opacity 0.25s ease; z-index: 5;
    }
    .polaroid-frame:hover .polaroid-sheen { opacity: 1; }
    .polaroid-frame.dragover {
      transform: rotate(0deg) translateY(-4px) scale(1.02) !important;
      box-shadow: 0 22px 46px rgba(240, 109, 67, 0.24);
    }
    .polaroid-frame input { display: none; }

    .photo-window {
      width: 100%; aspect-ratio: 1 / 1;
      border-radius: 18px;
      background: var(--soft);
      border: 2px dashed rgba(240, 109, 67, 0.32);
      overflow: hidden;
      display: flex; align-items: center; justify-content: center;
      position: relative;
    }
    .photo-window.has-img { border-style: solid; border-color: var(--line); }
    .photo-window img.main-photo {
      width: 100%; height: 100%; object-fit: cover;
      transition: transform 0.45s ease;
    }
    .polaroid-frame:hover .photo-window img.main-photo { transform: scale(1.04); }
    .photo-window img.heatmap-overlay {
      position: absolute; inset: 0; width: 100%; height: 100%;
      object-fit: cover; pointer-events: none;
      opacity: 0; transition: opacity 0.35s ease;
      mix-blend-mode: normal;
    }
    .photo-window.show-heatmap img.heatmap-overlay { opacity: 1; }
    .photo-window video { width: 100%; height: 100%; object-fit: cover; transform: scaleX(-1); }

    .scan-beam {
      position: absolute; left: 0; right: 0; height: 4px;
      background: linear-gradient(90deg, transparent, #ff7e54, #ffd166, transparent);
      box-shadow: 0 0 18px #ff7e54; top: 0; display: none;
      animation: scanSweep 1.05s ease-in-out infinite; z-index: 4;
    }
    .photo-window.scanning .scan-beam { display: block; }
    @keyframes scanSweep {
      0% { top: 5%; opacity: 0.3; }
      50% { top: 92%; opacity: 1; }
      100% { top: 5%; opacity: 0.3; }
    }
    .empty-prompt { text-align: center; padding: 20px; color: var(--muted); font-size: 13.5px; line-height: 1.75; }
    .empty-emoji { font-size: 46px; display: block; margin-bottom: 8px; animation: bob 2.8s ease-in-out infinite; }
    @keyframes bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }

    .polaroid-caption {
      margin-top: 14px; display: flex; align-items: center; justify-content: space-between;
      gap: 8px; font-size: 12.5px; color: var(--muted);
    }
    .mini-pill {
      padding: 4px 10px; border-radius: 999px;
      background: var(--soft); border: 1px solid var(--line);
      font-size: 11.5px; font-weight: 600; color: var(--ink-2); flex-shrink: 0;
    }

    .stage-tools {
      display: flex; gap: 8px; margin-top: 14px; flex-wrap: wrap; justify-content: center;
    }
    .tool-chip {
      border: 1px solid var(--line); background: var(--card-solid); color: var(--ink-2);
      border-radius: 999px; padding: 7px 13px; font-size: 12px; font-weight: 700;
      cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
      box-shadow: 0 4px 12px rgba(92, 64, 40, 0.06);
      transition: all 0.2s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .tool-chip:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-2px); }
    .tool-chip.active-on {
      background: linear-gradient(135deg, #ff7e54, #f59e0b);
      color: #fff; border-color: transparent;
      box-shadow: 0 6px 14px rgba(240, 109, 67, 0.3);
    }

    /* 历史/批量胶片条 */
    .filmstrip { width: 100%; margin-top: 18px; display: none; }
    .filmstrip-title { font-size: 12px; font-weight: 700; color: var(--muted); margin-bottom: 8px; text-align: center; }
    .filmstrip-row { display: flex; gap: 10px; overflow-x: auto; padding: 4px 2px 6px; justify-content: flex-start; }
    .film-card {
      flex: 0 0 auto; background: var(--card-solid); border: 1px solid var(--line);
      border-radius: 14px; padding: 5px 10px 5px 5px;
      display: flex; align-items: center; gap: 8px; cursor: pointer;
      transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.2s;
    }
    .film-card:hover { transform: translateY(-3px) scale(1.03); border-color: var(--accent); }
    .film-card img { width: 36px; height: 36px; border-radius: 10px; object-fit: cover; }
    .film-card b { display: block; font-size: 12px; }
    .film-card small { display: block; font-size: 10.5px; color: var(--muted); }

    /* 右侧结果卡片 */
    .result-shell { display: flex; flex-direction: column; justify-content: space-between; gap: 18px; position: relative; overflow: hidden; }
    .confetti-layer { position: absolute; inset: 0; pointer-events: none; overflow: hidden; }
    .spark { position: absolute; width: 8px; height: 8px; border-radius: 50%; animation: burst 0.9s cubic-bezier(.15,.85,.35,1) forwards; }
    @keyframes burst {
      0% { transform: translate(0, 0) scale(1); opacity: 1; }
      100% { transform: translate(var(--dx), var(--dy)) scale(0.2); opacity: 0; }
    }

    .result-banner {
      background: linear-gradient(135deg, var(--accent-soft), rgba(245, 158, 11, 0.09));
      border: 1px solid rgba(240, 109, 67, 0.18);
      border-radius: 22px; padding: 22px; min-height: 174px;
      display: flex; align-items: center; justify-content: center;
    }
    .result-idle { text-align: center; color: var(--muted); font-size: 14px; line-height: 1.85; }
    .result-content { width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 18px; }
    @media (max-width: 520px) { .result-content { flex-direction: column; text-align: center; } }

    .breed-vibe {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 12px; border-radius: 999px;
      background: var(--card-solid); border: 1px solid var(--line);
      font-size: 12px; font-weight: 700; color: var(--accent); margin-bottom: 8px;
    }
    .breed-name { font-size: 32px; font-weight: 900; line-height: 1.15; letter-spacing: 0.4px; }
    .breed-en { font-size: 13px; color: var(--muted); font-weight: 600; margin-left: 8px; }
    .breed-desc { margin-top: 8px; font-size: 13px; color: var(--ink-2); line-height: 1.6; }
    .cue-line {
      margin-top: 7px; font-size: 12px; font-weight: 600; color: var(--accent);
    }
    .tags-row { display: flex; gap: 7px; flex-wrap: wrap; margin-top: 10px; }
    .tag { font-size: 11.5px; font-weight: 700; padding: 4px 10px; border-radius: 999px; }
    .tag-soft { background: var(--card-solid); color: var(--muted); border: 1px solid var(--line); }
    .tag-ok { background: var(--mint-soft); color: var(--mint); }
    .tag-warn { background: var(--warn-soft); color: var(--warn); }
    .tag-bad { background: var(--rose-soft); color: var(--rose); }

    .traits-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 14px; }
    .trait-box { background: var(--card-solid); border: 1px solid var(--line); border-radius: 13px; padding: 8px 10px; text-align: center; }
    .trait-box span { display: block; font-size: 11px; color: var(--muted); }
    .trait-dots { margin-top: 4px; font-size: 11px; letter-spacing: 2px; color: var(--accent); }

    .ring-wrap { position: relative; width: 108px; height: 108px; flex-shrink: 0; }
    .ring-wrap svg { width: 108px; height: 108px; transform: rotate(-90deg); }
    .ring-bg { fill: none; stroke: var(--line); stroke-width: 9; }
    .ring-fg {
      fill: none; stroke: url(#sunsetGrad); stroke-width: 9; stroke-linecap: round;
      transition: stroke-dashoffset 0.65s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .ring-center { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
    .ring-center b { font-size: 18px; font-weight: 900; }
    .ring-center span { font-size: 10.5px; color: var(--muted); }

    .section-label { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; font-weight: 700; color: var(--muted); margin-bottom: 10px; }
    .prob-stack { display: flex; flex-direction: column; gap: 11px; }
    .prob-item { display: flex; flex-direction: column; gap: 5px; }
    .prob-top { display: flex; justify-content: space-between; align-items: center; font-size: 13.5px; }
    .prob-left { display: flex; align-items: center; gap: 8px; }
    .medal {
      width: 22px; height: 22px; border-radius: 50%;
      display: grid; place-items: center; font-size: 11.5px; font-weight: 800;
      background: var(--soft); color: var(--muted);
    }
    .prob-item:first-child .medal { background: linear-gradient(135deg, #ff7e54, #f59e0b); color: #fff; }
    .bar-bg { height: 11px; border-radius: 999px; background: var(--soft); overflow: hidden; }
    .bar-fg {
      height: 100%; border-radius: 999px; width: 0%;
      background: linear-gradient(90deg, #ff7e54, #ffb649);
      transition: width 0.55s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .prob-item:not(:first-child) .bar-fg { background: linear-gradient(90deg, #d6c8ba, #e7ddd3); }
    [data-theme="dark"] .prob-item:not(:first-child) .bar-fg { background: linear-gradient(90deg, #574b42, #716358); }

    /* 拍立得画廊 + 错峰发牌动效 */
    .gallery-card { margin-top: 26px; }
    .gallery-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
    .gallery-head h2 { margin: 0; font-size: 19px; font-weight: 800; }
    .btn-warm {
      border: none; border-radius: 999px; padding: 9px 18px;
      font-size: 13px; font-weight: 700; color: #fff;
      background: linear-gradient(135deg, #ff7e54, #f59e0b);
      box-shadow: 0 8px 18px rgba(240, 109, 67, 0.28);
      cursor: pointer; transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .btn-warm:hover { transform: translateY(-2px) scale(1.03); }

    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
    .chip {
      border: 1px solid var(--line); background: var(--soft); color: var(--ink-2);
      border-radius: 999px; padding: 6px 14px; font-size: 12.5px; font-weight: 700;
      cursor: pointer; transition: all 0.22s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .chip:hover { transform: translateY(-2px); border-color: var(--accent); color: var(--accent); }
    .chip.active { background: var(--ink); color: var(--bg); border-color: var(--ink); box-shadow: 0 6px 14px rgba(43, 33, 26, 0.2); }

    .polaroid-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(146px, 1fr));
      gap: 18px; padding: 6px 2px;
    }
    .mini-polaroid {
      background: var(--card-solid); border: 1px solid var(--line);
      border-radius: 16px; padding: 8px 8px 12px;
      box-shadow: 0 8px 20px rgba(72, 48, 28, 0.08);
      cursor: pointer; text-align: center;
      opacity: 0;
      animation: dealCard 0.42s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
      transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.25s ease;
    }
    @keyframes dealCard {
      from { opacity: 0; transform: translateY(18px) scale(0.92); }
      to { opacity: 1; transform: translateY(0) scale(1) rotate(var(--tilt, 0deg)); }
    }
    .mini-polaroid:hover {
      transform: rotate(0deg) translateY(-6px) scale(1.06) !important;
      box-shadow: 0 18px 34px rgba(240, 109, 67, 0.22);
      z-index: 5;
    }
    .mini-polaroid img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 11px; display: block; margin-bottom: 8px; }
    .mini-polaroid b { display: block; font-size: 13px; color: var(--ink); }
    .mini-polaroid small { display: block; font-size: 11px; color: var(--muted); margin-top: 1px; }

    /* 犬种杂志图鉴网格 */
    .dex-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(265px, 1fr));
      gap: 20px;
    }
    .dex-card {
      background: var(--card);
      backdrop-filter: blur(16px);
      border: 1px solid var(--line);
      border-radius: 24px;
      overflow: hidden;
      box-shadow: var(--shadow);
      display: flex;
      flex-direction: column;
      transition: transform 0.28s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.25s ease;
    }
    .dex-card:hover { transform: translateY(-5px); box-shadow: 0 22px 44px rgba(240, 109, 67, 0.16); }
    .dex-cover { position: relative; aspect-ratio: 4 / 3; overflow: hidden; background: var(--soft); }
    .dex-cover img { width: 100%; height: 100%; object-fit: cover; transition: transform 0.45s ease; }
    .dex-card:hover .dex-cover img { transform: scale(1.06); }
    .dex-acc {
      position: absolute; top: 12px; right: 12px;
      background: rgba(24, 20, 18, 0.72); color: #fff;
      backdrop-filter: blur(8px);
      font-size: 11.5px; font-weight: 700; padding: 4px 10px; border-radius: 999px;
    }
    .dex-body { padding: 16px 18px 18px; flex: 1; display: flex; flex-direction: column; justify-content: space-between; gap: 10px; }
    .dex-title { font-size: 19px; font-weight: 800; display: flex; align-items: baseline; gap: 6px; }
    .dex-title small { font-size: 12px; color: var(--muted); font-weight: 600; }
    .dex-cue { font-size: 12px; color: var(--accent); font-weight: 600; line-height: 1.5; }
    .dex-desc { font-size: 12.5px; color: var(--ink-2); line-height: 1.6; }
    .dex-foot { display: flex; justify-content: space-between; align-items: center; padding-top: 8px; border-top: 1px solid var(--line); }

    /* 评估面板 */
    .eval-layout { display: grid; grid-template-columns: 0.95fr 1.4fr; gap: 22px; }
    @media (max-width: 960px) { .eval-layout { grid-template-columns: 1fr; } }
    .cm-wrap { overflow-x: auto; }
    table.cm { width: 100%; border-collapse: separate; border-spacing: 4px; font-size: 12px; text-align: center; }
    table.cm th { color: var(--muted); font-weight: 700; padding: 6px 4px; font-size: 11.5px; }
    table.cm td { border-radius: 9px; padding: 8px 4px; min-width: 44px; font-weight: 800; transition: transform 0.16s cubic-bezier(0.34, 1.56, 0.64, 1); }
    table.cm td:hover { transform: scale(1.12); }

    /* 热力图透明度微调 + 全屏灯箱 + 人机猜狗 PK + PCA 散点图 */
    .hm-slider-wrap {
      display: none;
      align-items: center;
      gap: 8px;
      margin-top: 10px;
      background: var(--card-solid);
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 5px 14px;
      font-size: 11.5px;
      font-weight: 700;
      color: var(--ink-2);
    }
    .hm-slider-wrap.show { display: inline-flex; }
    .hm-slider-wrap input[type="range"] { width: 110px; accent-color: var(--accent); cursor: pointer; }

    .lightbox {
      position: fixed; inset: 0; z-index: 120;
      background: rgba(18, 14, 12, 0.78);
      backdrop-filter: blur(12px);
      display: none; align-items: center; justify-content: center;
      padding: 24px;
    }
    .lightbox.open { display: flex; animation: panelIn 0.22s ease; }
    .lightbox-box {
      position: relative;
      max-width: min(560px, 92vw);
      width: 100%;
      background: var(--card-solid);
      border-radius: 24px;
      padding: 16px;
      box-shadow: 0 28px 64px rgba(0,0,0,0.45);
    }
    .lightbox-img-wrap {
      position: relative; width: 100%; aspect-ratio: 1 / 1;
      border-radius: 16px; overflow: hidden; background: var(--soft);
    }
    .lightbox-img-wrap img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
    .lightbox-close {
      position: absolute; top: -14px; right: -14px;
      width: 36px; height: 36px; border-radius: 50%;
      border: none; background: var(--ink); color: var(--bg);
      font-size: 18px; font-weight: 800; cursor: pointer;
      box-shadow: 0 6px 16px rgba(0,0,0,0.3);
    }

    /* 人机猜狗 PK 竞技场 */
    .pk-wrap { max-width: 860px; margin: 0 auto; }
    .pk-scorebar {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 20px;
    }
    .pk-stat {
      background: var(--card); border: 1px solid var(--line); border-radius: 20px;
      padding: 14px 18px; text-align: center; box-shadow: var(--shadow);
    }
    .pk-stat span { display: block; font-size: 12px; color: var(--muted); font-weight: 700; }
    .pk-stat b { display: block; font-size: 26px; font-weight: 900; margin-top: 2px; color: var(--accent); }
    .pk-stage {
      display: grid; grid-template-columns: 0.95fr 1.05fr; gap: 24px; align-items: center;
    }
    @media (max-width: 760px) { .pk-stage { grid-template-columns: 1fr; } }
    .pk-photo {
      width: 100%; aspect-ratio: 1 / 1; border-radius: 22px; overflow: hidden;
      border: 6px solid var(--card-solid); box-shadow: var(--polaroid-shadow);
      background: var(--soft);
    }
    .pk-photo img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .pk-options { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px; }
    .pk-opt {
      border: 2px solid var(--line); background: var(--card-solid); color: var(--ink);
      border-radius: 16px; padding: 14px 12px; font-size: 15px; font-weight: 800;
      cursor: pointer; transition: all 0.2s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    .pk-opt:hover:not(:disabled) { border-color: var(--accent); transform: translateY(-2px); color: var(--accent); }
    .pk-opt.correct { background: var(--mint-soft); border-color: var(--mint); color: var(--mint); }
    .pk-opt.wrong { background: var(--rose-soft); border-color: var(--rose); color: var(--rose); }
    .pk-verdict {
      margin-top: 16px; padding: 14px 16px; border-radius: 16px;
      background: var(--soft); border: 1px solid var(--line);
      font-size: 13.5px; line-height: 1.7; display: none;
    }

    /* 2D PCA 特征空间散点图 */
    .pca-card { margin-top: 22px; }
    .pca-stage {
      position: relative; width: 100%; height: 390px;
      border-radius: 18px; background: var(--soft); border: 1px solid var(--line);
      overflow: hidden;
    }
    .pca-stage canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
    .pca-tip {
      position: absolute; pointer-events: none; z-index: 10;
      background: var(--card-solid); border: 1px solid var(--line);
      border-radius: 14px; padding: 8px 11px;
      box-shadow: 0 12px 28px rgba(43, 33, 26, 0.18);
      display: none; align-items: center; gap: 10px;
      font-size: 12px;
    }
    .pca-tip img { width: 46px; height: 46px; border-radius: 9px; object-fit: cover; }
    .pca-legend {
      display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; justify-content: center;
    }
    .pca-leg-item {
      display: inline-flex; align-items: center; gap: 5px;
      font-size: 12px; font-weight: 700; color: var(--ink-2);
    }
    .pca-leg-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

    /* 误判案例解剖台 + 双图余弦相似度弹窗 */
    .err-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(186px, 1fr));
      gap: 14px;
    }
    .err-card {
      background: var(--card-solid); border: 1px solid rgba(217, 70, 98, 0.26);
      border-radius: 16px; padding: 10px; cursor: pointer;
      transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.2s;
    }
    .err-card:hover { transform: translateY(-4px); box-shadow: 0 14px 28px rgba(217, 70, 98, 0.16); }
    .err-card img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 11px; margin-bottom: 8px; display: block; }
    .err-meta { font-size: 12px; line-height: 1.55; }

    .compare-box {
      max-width: min(760px, 94vw);
      width: 100%;
      background: var(--card-solid);
      border: 1px solid var(--line);
      border-radius: 26px;
      padding: 24px;
      box-shadow: 0 28px 64px rgba(0, 0, 0, 0.42);
      position: relative;
    }
    .compare-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 14px;
    }
    @media (max-width: 640px) { .compare-grid { grid-template-columns: 1fr; } }
    .cmp-slot {
      border: 2px dashed var(--line); border-radius: 18px; padding: 12px;
      background: var(--soft); text-align: center; cursor: pointer;
      transition: border-color 0.2s ease;
    }
    .cmp-slot:hover { border-color: var(--accent); }
    .cmp-slot img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 13px; display: block; margin-bottom: 8px; }
    .cmp-res {
      margin-top: 16px; padding: 16px 18px; border-radius: 18px;
      background: linear-gradient(135deg, var(--accent-soft), rgba(245, 158, 11, 0.08));
      border: 1px solid var(--line); text-align: center;
    }
    .cmp-score { font-size: 32px; font-weight: 900; color: var(--accent); line-height: 1.2; }

    /* Toast */
    .toast {
      position: fixed; bottom: 26px; left: 50%;
      transform: translateX(-50%) translateY(24px);
      background: var(--ink); color: var(--bg);
      padding: 11px 20px; border-radius: 999px;
      font-size: 13px; font-weight: 700;
      box-shadow: 0 12px 30px rgba(43, 33, 26, 0.25);
      opacity: 0; pointer-events: none;
      transition: all 0.3s cubic-bezier(0.34, 1.56, 0.64, 1); z-index: 99;
    }
    .toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }
  </style>
</head>
<body>
  <div class="ambient" aria-hidden="true">
    <div class="blob b1"></div>
    <div class="blob b2"></div>
    <div class="blob b3"></div>
    <div class="blob b4"></div>
  </div>
  <div class="paper-grain" aria-hidden="true"></div>

  <div class="page">
    <nav class="nav">
      <div class="logo">
        <div class="logo-badge">🐾</div>
        <div>
          <b>毛孩子图鉴</b>
          <small>ResNet18 视觉识别实验室</small>
        </div>
      </div>

      <div class="nav-switch">
        <button class="tab-btn active" data-tab="detect">📸 拍照识犬</button>
        <button class="tab-btn" data-tab="pk">🎮 人机猜狗 PK</button>
        <button class="tab-btn" data-tab="dex">📖 犬种图鉴</button>
        <button class="tab-btn" data-tab="eval">🏆 成绩单 &amp; 特征空间</button>
      </div>

      <div class="nav-right">
        <button class="tool-chip" id="btnOpenCompare" style="padding:6px 12px;">⚖️ 双图对比</button>
        <span class="acc-pill">实测 __ACCURACY_BADGE__</span>
        <button class="theme-btn" id="btnSound" title="开启 / 静音轻音效">🔊</button>
        <button class="theme-btn" id="btnTheme" title="切换 4 套主题皮肤（奶油/抹茶/极光/暖夜）">🍑</button>
      </div>
    </nav>

    <header class="hero">
      <div class="hero-eyebrow">✨ 第六次课程任务 · 10 大热门犬种 · 600 张真实自然照片（5:5 划分）</div>
      <h1>丢一张狗狗照片进来，看 AI 怎么认出它</h1>
      <p>支持点击选图、<strong>一次拖入多张批量识别</strong>、<strong>Ctrl + V</strong> 粘贴网图、摄像头现场抓拍，还能一键开启 <strong>AI 视线热力图</strong> 查看模型关注的五官区域。</p>
    </header>

    <div class="marquee-wrap">
      <div class="marquee-track" id="marqueeTrack"></div>
    </div>

    <!-- 视图 1：拍照识犬 -->
    <div class="panel active" id="panel-detect">
      <div class="studio">
        <section class="glass-card polaroid-stage">
          <div class="polaroid-frame" id="dropzone">
            <div class="polaroid-sheen"></div>
            <input type="file" id="fileInput" accept="image/*" multiple />
            <div class="photo-window" id="previewBox">
              <div class="scan-beam"></div>
              <div class="empty-prompt">
                <span class="empty-emoji">🐶</span>
                点我选图 / 拖入单张或多张照片<br/>
                或者直接按 <strong>Ctrl + V</strong> 粘贴
              </div>
            </div>
            <div class="polaroid-caption">
              <span id="photoCaption">等待一张可爱的狗狗照片...</span>
              <span class="mini-pill">换图</span>
            </div>
          </div>

          <div class="stage-tools">
            <button class="tool-chip" id="btnCam">📷 摄像头拍犬</button>
            <button class="tool-chip active-on" id="btnSnap" style="display:none;">✨ 咔嚓识别</button>
            <button class="tool-chip" id="btnHeatmap" style="display:none;">🔥 AI 视线热力图</button>
            <button class="tool-chip" id="btnZoom" style="display:none;">🔎 放大看图</button>
            <button class="tool-chip" id="btnSaveCard" style="display:none;">🎴 保存拍立得卡</button>
            <button class="tool-chip" id="btnCopyRes" style="display:none;">📋 复制结果</button>
          </div>
          <div class="hm-slider-wrap" id="hmSliderWrap">
            <span>热力图强度</span>
            <input type="range" id="hmSlider" min="15" max="100" value="85" />
            <span id="hmVal">85%</span>
          </div>

          <div class="filmstrip" id="historyWrap">
            <div class="filmstrip-title">最近识别 / 批量队列（点击回看）</div>
            <div class="filmstrip-row" id="historyList"></div>
          </div>
        </section>

        <section class="glass-card result-shell">
          <div class="confetti-layer" id="confettiLayer"></div>

          <div class="result-banner" id="resultMain">
            <div class="result-idle">
              左边放一张狗狗照片，或在下方拍立得画廊里随便点一只<br/>
              马上告诉你它是哪种毛孩子，还能查看 <strong>AI 视线热力图</strong> ✨
            </div>
          </div>

          <div>
            <div class="section-label">
              <span>最有可能的 5 个犬种</span>
              <span>ResNet18 深度视觉特征</span>
            </div>
            <div class="prob-stack" id="probList"></div>
          </div>
        </section>
      </div>

      <section class="glass-card gallery-card" id="gallerySection">
        <div class="gallery-head">
          <h2>📸 真实测试集拍立得画廊</h2>
          <button class="btn-warm" id="btnRefresh">🎲 换一批毛孩子</button>
        </div>
        <div class="chips" id="breedChips"></div>
        <div class="polaroid-grid" id="samplesGrid"></div>
      </section>
    </div>

    <!-- 视图 2：人机猜狗 PK 挑战 -->
    <div class="panel" id="panel-pk">
      <div class="pk-wrap">
        <div class="pk-scorebar">
          <div class="pk-stat"><span>🧑 人类得分</span><b id="pkHumanScore">0</b></div>
          <div class="pk-stat"><span>🤖 ResNet18 得分</span><b id="pkAiScore">0</b></div>
          <div class="pk-stat"><span>🔥 当前连胜 / 回合</span><b id="pkStreak">0 / 0</b></div>
        </div>
        <section class="glass-card">
          <div class="pk-stage">
            <div class="pk-photo"><img id="pkImg" src="" alt="神秘狗狗" /></div>
            <div>
              <div class="breed-vibe">🎮 看图盲猜 · 4 选 1 挑战</div>
              <h2 style="margin:4px 0 6px;font-size:22px;">这只毛孩子是什么犬种？</h2>
              <p style="margin:0;font-size:13px;color:var(--muted);">从下面 4 个犬种里选出你的答案，看看你和 ResNet18 谁更懂狗！</p>
              <div class="pk-options" id="pkOptions"></div>
              <div class="pk-verdict" id="pkVerdict"></div>
              <div style="margin-top:16px;display:flex;gap:10px;flex-wrap:wrap;">
                <button class="btn-warm" id="btnPkNext">🎲 下一题</button>
                <button class="tool-chip" id="btnPkInspect" style="display:none;">🔥 查看 AI 热力图分析</button>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>

    <!-- 视图 3：10 大犬种杂志图鉴 -->
    <div class="panel" id="panel-dex">
      <div class="dex-grid" id="dexGrid"></div>
    </div>

    <!-- 视图 4：成绩单 & 混淆矩阵 & 2D 特征空间 -->
    <div class="panel" id="panel-eval">
      <div class="eval-layout">
        <section class="glass-card">
          <div class="gallery-head">
            <h2>🏆 10 种犬种各自测试精度</h2>
          </div>
          <div class="prob-stack" id="evalPerClass"></div>
        </section>
        <section class="glass-card">
          <div class="gallery-head">
            <h2>🎨 10 × 10 热力混淆矩阵</h2>
          </div>
          <div class="cm-wrap" id="cmWrap"></div>
        </section>
      </div>

      <section class="glass-card pca-card">
        <div class="gallery-head">
          <div>
            <h2>🌌 300 张测试照片 · 2D 深度特征聚类空间（PCA 降维）</h2>
            <p style="margin:4px 0 0;font-size:12.5px;color:var(--muted);" id="pcaSubtitle">
              每个圆点代表 1 张真实狗狗照片的 ResNet18 512 维特征投影，同类狗狗自然聚成簇；悬停看照片，点击任意圆点直接跳转识别！
            </p>
          </div>
        </div>
        <div class="pca-stage" id="pcaStage">
          <canvas id="pcaCanvas"></canvas>
          <div class="pca-tip" id="pcaTip"></div>
        </div>
        <div class="pca-legend" id="pcaLegend"></div>
      </section>
      <section class="glass-card pca-card">
        <div class="gallery-head">
          <div>
            <h2>🔬 误判边缘案例解剖台（点击即刻打开 AI 视线热力图）</h2>
            <p style="margin:4px 0 0;font-size:12.5px;color:var(--muted);">
              300 张真实测试照片中仅有的少数误判样本，直观分析相近犬种的视觉混淆原因。
            </p>
          </div>
        </div>
        <div class="err-grid" id="errGrid"></div>
      </section>
    </div>
  </div>

  <!-- 双图余弦相似度对比弹窗 -->
  <div class="lightbox" id="compareModal">
    <div class="compare-box">
      <button class="lightbox-close" id="btnCmpClose">×</button>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;font-size:19px;">⚖️ 双图深度特征相似度对比</h2>
          <p style="margin:4px 0 0;font-size:12.5px;color:var(--muted);">对比任意两张狗狗照片在 ResNet18 512 维特征空间中的余弦相似度</p>
        </div>
        <button class="btn-warm" id="btnCmpRandom" style="padding:7px 14px;font-size:12px;">🎲 随机挑两只比一比</button>
      </div>
      <div class="compare-grid">
        <div class="cmp-slot" id="cmpSlotA">
          <input type="file" id="cmpFileA" accept="image/*" style="display:none;" />
          <div id="cmpViewA" style="padding:36px 10px;color:var(--muted);font-size:13px;">点击上传狗狗 A 照片</div>
          <b id="cmpLabelA">待选择</b>
        </div>
        <div class="cmp-slot" id="cmpSlotB">
          <input type="file" id="cmpFileB" accept="image/*" style="display:none;" />
          <div id="cmpViewB" style="padding:36px 10px;color:var(--muted);font-size:13px;">点击上传狗狗 B 照片</div>
          <b id="cmpLabelB">待选择</b>
        </div>
      </div>
      <div class="cmp-res" id="cmpResult">
        <div style="color:var(--muted);font-size:13.5px;">选择或随机抽取两张狗狗照片，立即计算 512 维特征余弦相似度 ✨</div>
      </div>
    </div>
  </div>

  <div class="lightbox" id="lightbox">
    <div class="lightbox-box">
      <button class="lightbox-close" id="btnLbClose">×</button>
      <div class="lightbox-img-wrap">
        <img id="lbPhoto" src="" alt="放大预览" />
        <img id="lbHeat" src="" alt="热力图" style="display:none;" />
      </div>
      <div style="margin-top:12px;display:flex;justify-content:space-between;align-items:center;font-size:13px;color:var(--muted);">
        <span id="lbCaption"></span>
        <span style="font-size:12px;">点击空白处关闭</span>
      </div>
      <section class="glass-card pca-card">
        <div class="gallery-head">
          <div>
            <h2>🔬 误判边缘案例解剖台（点击即刻打开 AI 视线热力图）</h2>
            <p style="margin:4px 0 0;font-size:12.5px;color:var(--muted);">
              300 张真实测试照片中仅有的少数误判样本，直观分析相近犬种的视觉混淆原因。
            </p>
          </div>
        </div>
        <div class="err-grid" id="errGrid"></div>
      </section>
    </div>
  </div>

  <!-- 双图余弦相似度对比弹窗 -->
  <div class="lightbox" id="compareModal">
    <div class="compare-box">
      <button class="lightbox-close" id="btnCmpClose">×</button>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;font-size:19px;">⚖️ 双图深度特征相似度对比</h2>
          <p style="margin:4px 0 0;font-size:12.5px;color:var(--muted);">对比任意两张狗狗照片在 ResNet18 512 维特征空间中的余弦相似度</p>
        </div>
        <button class="btn-warm" id="btnCmpRandom" style="padding:7px 14px;font-size:12px;">🎲 随机挑两只比一比</button>
      </div>
      <div class="compare-grid">
        <div class="cmp-slot" id="cmpSlotA">
          <input type="file" id="cmpFileA" accept="image/*" style="display:none;" />
          <div id="cmpViewA" style="padding:36px 10px;color:var(--muted);font-size:13px;">点击上传狗狗 A 照片</div>
          <b id="cmpLabelA">待选择</b>
        </div>
        <div class="cmp-slot" id="cmpSlotB">
          <input type="file" id="cmpFileB" accept="image/*" style="display:none;" />
          <div id="cmpViewB" style="padding:36px 10px;color:var(--muted);font-size:13px;">点击上传狗狗 B 照片</div>
          <b id="cmpLabelB">待选择</b>
        </div>
      </div>
      <div class="cmp-res" id="cmpResult">
        <div style="color:var(--muted);font-size:13.5px;">选择或随机抽取两张狗狗照片，立即计算 512 维特征余弦相似度 ✨</div>
      </div>
    </div>
  </div>

  <div class="toast" id="toast"></div>

  <script>
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const previewBox = document.getElementById("previewBox");
    const photoCaption = document.getElementById("photoCaption");
    const resultMain = document.getElementById("resultMain");
    const probList = document.getElementById("probList");
    const samplesGrid = document.getElementById("samplesGrid");
    const breedChips = document.getElementById("breedChips");
    const btnRefresh = document.getElementById("btnRefresh");
    const historyWrap = document.getElementById("historyWrap");
    const historyList = document.getElementById("historyList");
    const btnTheme = document.getElementById("btnTheme");
    const toastEl = document.getElementById("toast");
    const confettiLayer = document.getElementById("confettiLayer");
    const btnCam = document.getElementById("btnCam");
    const btnSnap = document.getElementById("btnSnap");
    const btnHeatmap = document.getElementById("btnHeatmap");
    const btnZoom = document.getElementById("btnZoom");
    const btnSaveCard = document.getElementById("btnSaveCard");
    const btnCopyRes = document.getElementById("btnCopyRes");
    const btnSound = document.getElementById("btnSound");
    const hmSliderWrap = document.getElementById("hmSliderWrap");
    const hmSlider = document.getElementById("hmSlider");
    const hmVal = document.getElementById("hmVal");
    const lightbox = document.getElementById("lightbox");
    const lbPhoto = document.getElementById("lbPhoto");
    const lbHeat = document.getElementById("lbHeat");
    const lbCaption = document.getElementById("lbCaption");
    const marqueeTrack = document.getElementById("marqueeTrack");

    let soundOn = true;
    let audioCtx = null;
    function playTone(freq, dur = 0.14, delay = 0, gainVal = 0.06) {
      if (!soundOn) return;
      try {
        audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, audioCtx.currentTime + delay);
        gain.gain.setValueAtTime(0.0001, audioCtx.currentTime + delay);
        gain.gain.exponentialRampToValueAtTime(gainVal, audioCtx.currentTime + delay + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + delay + dur);
        osc.connect(gain); gain.connect(audioCtx.destination);
        osc.start(audioCtx.currentTime + delay);
        osc.stop(audioCtx.currentTime + delay + dur + 0.02);
      } catch (e) {}
    }
    function playChime() { playTone(523.25, 0.16, 0); playTone(659.25, 0.16, 0.07); playTone(783.99, 0.24, 0.14); }
    function playShutter() { playTone(320, 0.06, 0, 0.05); playTone(640, 0.05, 0.04, 0.04); }

    btnSound.addEventListener("click", () => {
      soundOn = !soundOn;
      btnSound.textContent = soundOn ? "🔊" : "🔇";
      showToast(soundOn ? "🔊 已开启轻柔互动音效" : "🔇 已静音");
      if (soundOn) playTone(660, 0.12, 0);
    });

    const CLASSES = [
      { label: "husky", label_cn: "哈士奇", vibe: "🐺 帅气拆家小能手" },
      { label: "pembroke", label_cn: "柯基犬", vibe: "🦊 短腿元气小电臀" },
      { label: "golden_retriever", label_cn: "金毛寻回犬", vibe: "☀️ 治愈系暖男大金毛" },
      { label: "pug", label_cn: "巴哥犬", vibe: "🥟 憨萌褶皱小可爱" },
      { label: "beagle", label_cn: "比格犬", vibe: "🐰 大耳元气小猎犬" },
      { label: "samoyed", label_cn: "萨摩耶", vibe: "☁️ 软萌微笑天使" },
      { label: "pomeranian", label_cn: "博美犬", vibe: "🧸 蓬松行走小毛球" },
      { label: "chihuahua", label_cn: "吉娃娃", vibe: "👀 大眼机灵小精灵" },
      { label: "poodle", label_cn: "贵宾犬", vibe: "🐩 聪明卷毛小甜豆" },
      { label: "labrador", label_cn: "拉布拉多", vibe: "💛 温柔忠厚好伙伴" }
    ];

    let activeBreed = "";
    const historyItems = [];
    let toastTimer = null;
    let camStream = null;
    let lastPreviewSrc = null;
    let lastResultData = null;
    let heatmapOn = false;

    function showToast(msg) {
      toastEl.textContent = msg;
      toastEl.classList.add("show");
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2300);
    }

    function switchTab(tabName) {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabName));
      document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + tabName));
      if (tabName === "eval") setTimeout(drawPcaScatter, 60);
      if (tabName === "pk" && !pkCurrentSample) nextPkRound();
    }

    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // 轻点空白处的小爪印涟漪
    document.addEventListener("click", (e) => {
      if (e.target.closest("button, .polaroid-frame, .mini-polaroid, .film-card, .dex-card, input, table")) return;
      const paw = document.createElement("span");
      paw.className = "paw-ripple";
      paw.textContent = "🐾";
      paw.style.left = e.clientX + "px";
      paw.style.top = e.clientY + "px";
      document.body.appendChild(paw);
      setTimeout(() => paw.remove(), 760);
    });

    // 流动犬种丝带
    function buildMarquee() {
      const doubled = [...CLASSES, ...CLASSES];
      marqueeTrack.innerHTML = "";
      doubled.forEach(c => {
        const b = document.createElement("button");
        b.className = "ribbon-pill";
        b.textContent = `${c.vibe.split(" ")[0]} ${c.label_cn}`;
        b.addEventListener("click", () => {
          switchTab("detect");
          activeBreed = c.label;
          renderBreedChips();
          loadSamples();
          document.getElementById("gallerySection").scrollIntoView({ behavior: "smooth", block: "start" });
          showToast(`已筛选「${c.label_cn}」测试集画廊`);
        });
        marqueeTrack.appendChild(b);
      });
    }
    buildMarquee();

    // 3D 拍立得倾角 + 镜面高光
    dropzone.addEventListener("mousemove", (e) => {
      const rect = dropzone.getBoundingClientRect();
      const x = (e.clientX - rect.left) / rect.width;
      const y = (e.clientY - rect.top) / rect.height;
      const rotY = (x - 0.5) * 12;
      const rotX = (0.5 - y) * 12;
      dropzone.style.setProperty("--mx", `${(x * 100).toFixed(1)}%`);
      dropzone.style.setProperty("--my", `${(y * 100).toFixed(1)}%`);
      dropzone.style.transform = `rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) translateY(-4px) scale(1.015)`;
    });
    dropzone.addEventListener("mouseleave", () => {
      dropzone.style.transform = "rotate(-1.2deg)";
    });

    function launchConfetti() {
      confettiLayer.innerHTML = "";
      const colors = ["#ff7e54", "#ffb649", "#ffd166", "#52b788", "#f472b6"];
      for (let i = 0; i < 22; i++) {
        const dot = document.createElement("span");
        dot.className = "spark";
        const angle = (Math.PI * 2 * i) / 22 + (Math.random() - 0.5) * 0.3;
        const dist = 55 + Math.random() * 90;
        dot.style.left = "78%";
        dot.style.top = "26%";
        dot.style.background = colors[i % colors.length];
        dot.style.setProperty("--dx", `${Math.cos(angle) * dist}px`);
        dot.style.setProperty("--dy", `${Math.sin(angle) * dist}px`);
        confettiLayer.appendChild(dot);
      }
    }

    function animateCounter(el, target) {
      const start = performance.now();
      const dur = 520;
      function tick(now) {
        const p = Math.min(1, (now - start) / dur);
        const eased = 1 - Math.pow(1 - p, 3);
        el.textContent = `${(target * eased).toFixed(1)}%`;
        if (p < 1) requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    }

    const THEMES = [
      { id: "light", icon: "🍑", name: "奶油蜜桃主题" },
      { id: "matcha", icon: "🌿", name: "抹茶森林主题" },
      { id: "aurora", icon: "🌌", name: "极光蓝紫主题" },
      { id: "dark", icon: "🌙", name: "可可暖夜主题" }
    ];
    let themeIdx = 0;
    btnTheme.addEventListener("click", () => {
      themeIdx = (themeIdx + 1) % THEMES.length;
      const t = THEMES[themeIdx];
      document.documentElement.setAttribute("data-theme", t.id);
      btnTheme.textContent = t.icon;
      showToast(`🎨 已切换为「${t.name}」`);
      playTone(587.33 + themeIdx * 65, 0.12, 0, 0.04);
    });

    function renderProbs(items) {
      const sorted = [...items].sort((a, b) => b.prob - a.prob).slice(0, 5);
      probList.innerHTML = sorted.map((it, idx) => `
        <div class="prob-item">
          <div class="prob-top">
            <div class="prob-left">
              <span class="medal">${idx + 1}</span>
              <strong>${it.label_cn}</strong>
              <span style="color:var(--muted);font-size:12px;">${it.label}</span>
            </div>
            <strong>${it.prob.toFixed(2)}%</strong>
          </div>
          <div class="bar-bg">
            <div class="bar-fg" style="width:${Math.max(0, Math.min(100, it.prob))}%"></div>
          </div>
        </div>
      `).join("");
    }
    renderProbs(CLASSES.slice(0, 5).map(c => ({ ...c, prob: 0 })));

    function stopCamera() {
      if (camStream) {
        camStream.getTracks().forEach(t => t.stop());
        camStream = null;
      }
      btnCam.textContent = "📷 摄像头拍犬";
      btnCam.classList.remove("active-on");
      btnSnap.style.display = "none";
    }

    function showPreview(src, caption = "已加载照片", scanning = false, heatmapSrc = null) {
      stopCamera();
      lastPreviewSrc = src;
      previewBox.classList.add("has-img");
      previewBox.classList.toggle("scanning", scanning);
      previewBox.classList.toggle("show-heatmap", Boolean(heatmapOn && heatmapSrc));
      const hmTag = heatmapSrc ? `<img class="heatmap-overlay" src="${heatmapSrc}" alt="AI注意力热力图" />` : `<img class="heatmap-overlay" src="" alt="" style="display:none;" />`;
      previewBox.innerHTML = `<div class="scan-beam"></div><img class="main-photo" src="${src}" alt="待检测狗狗照片" />${hmTag}`;
      photoCaption.textContent = caption;
    }

    function attachHeatmap(heatmapSrc) {
      const hm = previewBox.querySelector("img.heatmap-overlay");
      if (hm && heatmapSrc) {
        hm.src = heatmapSrc;
        hm.style.display = "block";
        hm.style.opacity = heatmapOn ? (hmSlider.value / 100) : 0;
        previewBox.classList.toggle("show-heatmap", heatmapOn);
      }
      btnHeatmap.style.display = heatmapSrc ? "inline-flex" : "none";
      btnZoom.style.display = lastPreviewSrc ? "inline-flex" : "none";
      hmSliderWrap.classList.toggle("show", Boolean(heatmapOn && heatmapSrc));
    }

    btnHeatmap.addEventListener("click", (e) => {
      e.stopPropagation();
      heatmapOn = !heatmapOn;
      btnHeatmap.classList.toggle("active-on", heatmapOn);
      previewBox.classList.toggle("show-heatmap", heatmapOn);
      const hm = previewBox.querySelector("img.heatmap-overlay");
      if (hm) hm.style.opacity = heatmapOn ? (hmSlider.value / 100) : 0;
      hmSliderWrap.classList.toggle("show", heatmapOn);
      showToast(heatmapOn ? "🔥 已开启 AI 视线热力图（可拖动下方滑块调透明度）" : "已关闭热力图叠加");
    });

    hmSlider.addEventListener("input", () => {
      hmVal.textContent = hmSlider.value + "%";
      const hm = previewBox.querySelector("img.heatmap-overlay");
      if (hm && heatmapOn) hm.style.opacity = hmSlider.value / 100;
    });

    btnZoom.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!lastPreviewSrc) return;
      lbPhoto.src = lastPreviewSrc;
      if (heatmapOn && lastResultData && lastResultData.heatmap_data) {
        lbHeat.src = lastResultData.heatmap_data;
        lbHeat.style.display = "block";
        lbHeat.style.opacity = hmSlider.value / 100;
      } else {
        lbHeat.style.display = "none";
      }
      lbCaption.textContent = lastResultData
        ? `${lastResultData.pred_label_cn} · 把握度 ${lastResultData.confidence.toFixed(1)}%${heatmapOn ? "（含 AI 视线热力图）" : ""}`
        : photoCaption.textContent;
      lightbox.classList.add("open");
    });
    document.getElementById("btnLbClose").addEventListener("click", () => lightbox.classList.remove("open"));
    lightbox.addEventListener("click", (e) => { if (e.target === lightbox) lightbox.classList.remove("open"); });

    btnCam.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (camStream) {
        stopCamera();
        showToast("已关闭摄像头");
        return;
      }
      try {
        camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
        previewBox.classList.add("has-img");
        previewBox.classList.remove("show-heatmap");
        previewBox.innerHTML = `<video id="camVideo" autoplay playsinline></video>`;
        document.getElementById("camVideo").srcObject = camStream;
        photoCaption.textContent = "镜头对准狗狗后点击「咔嚓识别」";
        btnCam.textContent = "⏹ 关闭镜头";
        btnCam.classList.add("active-on");
        btnSnap.style.display = "inline-flex";
        showToast("📷 摄像头已开启，对准狗狗点击「咔嚓识别」");
      } catch (err) {
        showToast("无法打开摄像头：" + (err.message || "请检查权限"));
      }
    });

    btnSnap.addEventListener("click", (e) => {
      e.stopPropagation();
      const video = document.getElementById("camVideo");
      if (!video || !video.videoWidth) return;
      const side = Math.min(video.videoWidth, video.videoHeight);
      const sx = (video.videoWidth - side) / 2;
      const sy = (video.videoHeight - side) / 2;
      const canvas = document.createElement("canvas");
      canvas.width = 480; canvas.height = 480;
      const ctx = canvas.getContext("2d");
      ctx.translate(480, 0); ctx.scale(-1, 1);
      ctx.drawImage(video, sx, sy, side, side, 0, 0, 480, 480);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
      playShutter();
      stopCamera();
      showPreview(dataUrl, "摄像头抓拍", true);
      predictDataUrl(dataUrl, "摄像头抓拍", null);
    });

    btnSaveCard.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!lastPreviewSrc || !lastResultData) return;
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        const W = 720, H = 930;
        const c = document.createElement("canvas");
        c.width = W; c.height = H;
        const ctx = c.getContext("2d");

        ctx.fillStyle = "#fffdf9";
        ctx.fillRect(0, 0, W, H);
        ctx.strokeStyle = "#eadfd2";
        ctx.lineWidth = 4;
        ctx.strokeRect(2, 2, W - 4, H - 4);

        const pad = 44, box = W - pad * 2;
        const s = Math.min(img.width, img.height);
        const sx = (img.width - s) / 2, sy = (img.height - s) / 2;
        ctx.save();
        ctx.beginPath();
        ctx.roundRect(pad, pad, box, box, 24);
        ctx.clip();
        ctx.drawImage(img, sx, sy, s, s, pad, pad, box, box);
        ctx.restore();

        const y0 = pad + box + 56;
        ctx.fillStyle = "#2b211a";
        ctx.font = "bold 44px 'Microsoft YaHei', sans-serif";
        ctx.fillText(lastResultData.pred_label_cn, pad, y0);

        ctx.fillStyle = "#f06d43";
        ctx.font = "bold 24px 'Microsoft YaHei', sans-serif";
        const confTxt = `把握度 ${lastResultData.confidence.toFixed(1)}%`;
        ctx.fillText(confTxt, W - pad - ctx.measureText(confTxt).width, y0 - 4);

        ctx.fillStyle = "#6c5a4b";
        ctx.font = "22px 'Microsoft YaHei', sans-serif";
        ctx.fillText(lastResultData.vibe || "🐾 可爱毛孩子", pad, y0 + 44);

        ctx.fillStyle = "#9e8d7e";
        ctx.font = "18px 'Microsoft YaHei', sans-serif";
        const today = new Date().toISOString().slice(0, 10).replace(/-/g, ".");
        ctx.fillText(`毛孩子图鉴 · ResNet18 犬种识别  |  ${today}`, pad, H - 36);

        const a = document.createElement("a");
        a.download = `毛孩子拍立得_${lastResultData.pred_label_cn}.png`;
        a.href = c.toDataURL("image/png");
        a.click();
        showToast("🎴 拍立得纪念卡已保存！");
      };
      img.src = lastPreviewSrc;
    });

    function pushHistory(src, data, groundTruth) {
      historyItems.unshift({ src, data, groundTruth });
      if (historyItems.length > 12) historyItems.pop();
      historyWrap.style.display = "block";
      historyList.innerHTML = "";
      historyItems.forEach(item => {
        const el = document.createElement("div");
        el.className = "film-card";
        el.innerHTML = `
          <img src="${item.src}" alt="${item.data.pred_label_cn}" />
          <div>
            <b>${item.data.pred_label_cn}</b>
            <small>${item.data.confidence.toFixed(1)}%</small>
          </div>
        `;
        el.addEventListener("click", () => {
          showPreview(item.src, `${item.data.pred_label_cn} · ${item.data.confidence.toFixed(1)}%`, false, item.data.heatmap_data);
          renderResult(item.data, item.groundTruth, false);
        });
        historyList.appendChild(el);
      });
    }

    function renderResult(data, groundTruth, celebrate = true) {
      const tags = [];
      if (data.elapsed_ms !== undefined) tags.push(`<span class="tag tag-soft">⚡ ${data.elapsed_ms} ms</span>`);
      if (data.image_size) tags.push(`<span class="tag tag-soft">📐 ${data.image_size}</span>`);
      if (data.confidence < 55) {
        tags.push(`<span class="tag tag-warn">置信度偏低：可能不在当前 10 种犬种中</span>`);
      }
      if (groundTruth) {
        const ok = data.pred_label === groundTruth.label;
        tags.push(`<span class="tag ${ok ? "tag-ok" : "tag-bad"}">真实：${groundTruth.label_cn} · ${ok ? "答对啦 ✓" : "答错了"}</span>`);
      }

      const r = 43;
      const circ = 2 * Math.PI * r;
      const offset = circ * (1 - Math.max(0, Math.min(100, data.confidence)) / 100);
      const [energy, friendly, smart] = data.traits || [4, 4, 4];
      const dots = n => "●".repeat(n) + "<span style='opacity:0.22'>" + "●".repeat(5 - n) + "</span>";

      lastResultData = data;
      btnSaveCard.style.display = data.is_dog === false ? "none" : "inline-flex";
      btnCopyRes.style.display = "inline-flex";
      attachHeatmap(data.heatmap_data);

      if (data.is_dog === false) {
        const dogPct = (data.dog_score !== undefined ? data.dog_score : 0).toFixed(1);
        const guessObj = data.detected_object ? `<div style="margin-top:8px;font-size:14.5px;font-weight:800;color:var(--accent);">AI 觉得它更像：${data.detected_object}</div>` : "";
        resultMain.innerHTML = `
          <div style="width:100%;text-align:center;padding:8px 4px;">
            <div class="breed-vibe" style="color:var(--rose);border-color:rgba(217,70,98,0.3);background:var(--rose-soft);">🚫 非犬类物体拦截</div>
            <div class="breed-name" style="font-size:26px;margin-top:6px;">这看起来不是狗狗哦！</div>
            ${guessObj}
            <div class="breed-desc" style="margin-top:8px;">
              ImageNet-1K 通用视觉门控判定该画面含狗概率仅 <strong>${dogPct}%</strong>（阈值 30%），已自动拦截避免强行归类为犬种。
            </div>
            <div class="tags-row" style="justify-content:center;">
              <span class="tag tag-bad">含狗概率 ${dogPct}%</span>
              ${data.elapsed_ms !== undefined ? `<span class="tag tag-soft">⚡ ${data.elapsed_ms} ms</span>` : ""}
              ${data.image_size ? `<span class="tag tag-soft">📐 ${data.image_size}</span>` : ""}
            </div>
          </div>
        `;
        renderProbs(data.probabilities);
        if (celebrate) playTone(210, 0.22, 0, 0.05);
        return;
      }

      resultMain.innerHTML = `
        <div style="width:100%;">
          <div class="result-content">
            <div style="flex:1;min-width:0;">
              <div class="breed-vibe">${data.vibe || "🐾 可爱毛孩子"}</div>
              <div>
                <span class="breed-name">${data.pred_label_cn}</span>
                <span class="breed-en">${data.pred_label}</span>
              </div>
              <div class="breed-desc">${data.description}</div>
              ${data.cue ? `<div class="cue-line">${data.cue}</div>` : ""}
              <div class="tags-row">${tags.join("")}</div>
            </div>
            <div class="ring-wrap">
              <svg viewBox="0 0 108 108">
                <defs>
                  <linearGradient id="sunsetGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="#ff6b4a"/>
                    <stop offset="55%" stop-color="#ffa94d"/>
                    <stop offset="100%" stop-color="#ffd43b"/>
                  </linearGradient>
                </defs>
                <circle class="ring-bg" cx="54" cy="54" r="${r}"/>
                <circle class="ring-fg" cx="54" cy="54" r="${r}"
                  stroke-dasharray="${circ.toFixed(2)}"
                  stroke-dashoffset="${offset.toFixed(2)}"/>
              </svg>
              <div class="ring-center">
                <b id="confNum">0.0%</b>
                <span>把握度</span>
              </div>
            </div>
          </div>
          <div class="traits-grid">
            <div class="trait-box"><span>活力指数</span><div class="trait-dots">${dots(energy)}</div></div>
            <div class="trait-box"><span>粘人程度</span><div class="trait-dots">${dots(friendly)}</div></div>
            <div class="trait-box"><span>聪明机灵</span><div class="trait-dots">${dots(smart)}</div></div>
          </div>
        </div>
      `;
      animateCounter(document.getElementById("confNum"), data.confidence);
      renderProbs(data.probabilities);
      if (celebrate && data.confidence >= 85) { launchConfetti(); playChime(); }
    }

    async function predictDataUrl(dataUrl, labelHint = "上传照片", groundTruth = null) {
      previewBox.classList.add("scanning");
      resultMain.innerHTML = `<div class="result-idle">🔍 正在提取 ResNet18 深度视觉特征并生成注意力热力图...</div>`;
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_data: dataUrl })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "识别失败");
        photoCaption.textContent = data.is_dog === false ? `${labelHint} → 非犬类物体` : `${labelHint} → ${data.pred_label_cn}`;
        renderResult(data, groundTruth, true);
        pushHistory(dataUrl, data, groundTruth);
      } catch (err) {
        resultMain.innerHTML = `<div class="result-idle" style="color:var(--rose)">识别出错：${err.message}</div>`;
      } finally {
        previewBox.classList.remove("scanning");
      }
    }

    async function predictDatasetPath(filepath, groundTruth) {
      const src = `/dataset/${filepath}`;
      showPreview(src, `测试样本 · ${groundTruth.label_cn}`, true);
      resultMain.innerHTML = `<div class="result-idle">🔍 正在提取 ResNet18 深度视觉特征并生成注意力热力图...</div>`;
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_filepath: filepath })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "识别失败");
        renderResult(data, groundTruth, true);
        pushHistory(src, data, groundTruth);
      } catch (err) {
        resultMain.innerHTML = `<div class="result-idle" style="color:var(--rose)">识别出错：${err.message}</div>`;
      } finally {
        previewBox.classList.remove("scanning");
      }
    }

    function readFileAsDataUrl(file) {
      return new Promise((resolve, reject) => {
        const r = new FileReader();
        r.onload = () => resolve(r.result);
        r.onerror = reject;
        r.readAsDataURL(file);
      });
    }

    async function handleFiles(fileList, fromPaste = false) {
      const imgs = Array.from(fileList).filter(f => f && f.type && f.type.startsWith("image/"));
      if (!imgs.length) return;
      if (imgs.length > 1) {
        showToast(`📦 已接收 ${imgs.length} 张照片，开始批量识别...`);
      } else if (fromPaste) {
        showToast("📋 已粘贴剪贴板图片，正在识别...");
      }
      for (let i = 0; i < imgs.length; i++) {
        const f = imgs[i];
        const dataUrl = await readFileAsDataUrl(f);
        const label = fromPaste ? "剪贴板图片" : f.name;
        showPreview(dataUrl, imgs.length > 1 ? `批量 (${i + 1}/${imgs.length}) · ${label}` : label, true);
        await predictDataUrl(dataUrl, label, null);
      }
      if (imgs.length > 1) showToast(`✨ ${imgs.length} 张照片全部识别完成，可在胶片条中点选回看`);
    }

    dropzone.addEventListener("click", () => { if (!camStream) fileInput.click(); });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length) handleFiles(fileInput.files, false);
      fileInput.value = "";
    });

    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files.length) handleFiles(e.dataTransfer.files, false);
    });

    document.addEventListener("paste", (e) => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      const pasted = [];
      for (const it of items) {
        if (it.type && it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) pasted.push(f);
        }
      }
      if (pasted.length) handleFiles(pasted, true);
    });

    function renderBreedChips() {
      const all = [{ label: "", label_cn: "✨ 全部 10 类随机" }, ...CLASSES];
      breedChips.innerHTML = "";
      all.forEach(b => {
        const btn = document.createElement("button");
        btn.className = "chip" + (b.label === activeBreed ? " active" : "");
        btn.textContent = b.label_cn;
        btn.addEventListener("click", () => {
          activeBreed = b.label;
          renderBreedChips();
          loadSamples();
        });
        breedChips.appendChild(btn);
      });
    }

    async function loadSamples() {
      const q = activeBreed ? `count=10&breed=${encodeURIComponent(activeBreed)}` : "count=10";
      const res = await fetch(`/api/samples?${q}`);
      const data = await res.json();
      samplesGrid.innerHTML = "";
      data.samples.forEach((s, idx) => {
        const div = document.createElement("div");
        div.className = "mini-polaroid";
        div.style.setProperty("--tilt", idx % 2 === 0 ? "-1.5deg" : "1.5deg");
        div.style.animationDelay = `${idx * 40}ms`;
        div.innerHTML = `
          <img src="/dataset/${s.filepath}" alt="${s.label_cn}" />
          <b>${s.label_cn}</b>
          <small>${s.sample_id.replace("test_", "")}</small>
        `;
        div.addEventListener("click", () => {
          predictDatasetPath(s.filepath, s);
          window.scrollTo({ top: 120, behavior: "smooth" });
        });
        samplesGrid.appendChild(div);
      });
    }

    async function loadEvalAndDex() {
      const res = await fetch("/api/summary");
      const data = await res.json();

      // 渲染 10 大犬种杂志图鉴
      const dexGrid = document.getElementById("dexGrid");
      dexGrid.innerHTML = "";
      data.per_class.forEach(c => {
        const card = document.createElement("article");
        card.className = "dex-card";
        const [e, f, sm] = c.traits || [4, 4, 4];
        card.innerHTML = `
          <div class="dex-cover">
            <img src="/dataset/${c.rep_filepath}" alt="${c.label_cn}" />
            <span class="dex-acc">测试精度 ${c.accuracy.toFixed(1)}%</span>
          </div>
          <div class="dex-body">
            <div>
              <div class="breed-vibe" style="margin-bottom:6px;">${c.vibe}</div>
              <div class="dex-title">${c.label_cn} <small>${c.label}</small></div>
              <div class="dex-desc" style="margin-top:6px;">${c.desc}</div>
              <div class="dex-cue" style="margin-top:6px;">${c.cue}</div>
            </div>
            <div class="dex-foot">
              <span style="font-size:11.5px;color:var(--muted);font-weight:700;">活力 ${e}/5 · 粘人 ${f}/5 · 聪明 ${sm}/5</span>
              <button class="tool-chip" style="padding:5px 11px;font-size:11.5px;">去测它 →</button>
            </div>
          </div>
        `;
        card.querySelector("button").addEventListener("click", () => {
          switchTab("detect");
          activeBreed = c.label;
          renderBreedChips();
          loadSamples();
          document.getElementById("gallerySection").scrollIntoView({ behavior: "smooth", block: "start" });
        });
        dexGrid.appendChild(card);
      });

      // 渲染成绩单进度条
      const perEl = document.getElementById("evalPerClass");
      perEl.innerHTML = data.per_class.map((c, idx) => `
        <div class="prob-item">
          <div class="prob-top">
            <div class="prob-left">
              <span class="medal">${idx + 1}</span>
              <strong>${c.label_cn}</strong>
              <span style="color:var(--muted);font-size:12px;">${c.label}</span>
            </div>
            <strong>${c.accuracy.toFixed(2)}% (${c.correct}/${c.total})</strong>
          </div>
          <div class="bar-bg">
            <div class="bar-fg" style="width:${c.accuracy}%; background:linear-gradient(90deg,#2f9e66,#f59e0b);"></div>
          </div>
        </div>
      `).join("");

      // 渲染 10x10 热力混淆矩阵
      const cm = data.confusion_matrix;
      const cn = data.class_cn_list;
      const maxDiag = Math.max(...cm.map((row, i) => row[i]), 1);
      let html = `<table class="cm"><thead><tr><th>真实 \\ 预测</th>`;
      cn.forEach(name => { html += `<th>${name}</th>`; });
      html += `</tr></thead><tbody>`;
      cm.forEach((row, i) => {
        html += `<tr><th>${cn[i]}</th>`;
        row.forEach((val, j) => {
          let style = "background:var(--soft);color:var(--muted);opacity:0.45;";
          if (i === j) {
            const alpha = 0.28 + 0.68 * (val / maxDiag);
            style = `background:rgba(240,109,67,${alpha.toFixed(2)});color:#fff;`;
          } else if (val > 0) {
            style = "background:rgba(217,70,98,0.22);color:var(--rose);";
          }
          html += `<td style="${style}" title="真实：${cn[i]} → 预测：${cn[j]}（${val} 张）">${val}</td>`;
        });
        html += `</tr>`;
      });
      html += `</tbody></table>`;
      document.getElementById("cmWrap").innerHTML = html;
    }

    // ================= 人机猜狗 PK 挑战 =================
    let pkPool = [];
    let pkCurrentSample = null;
    let pkHuman = 0, pkAi = 0, pkRounds = 0, pkStreakCount = 0;

    async function ensurePkPool() {
      if (pkPool.length >= 4) return;
      const res = await fetch("/api/samples?count=30");
      const data = await res.json();
      pkPool = data.samples || [];
    }

    async function nextPkRound() {
      await ensurePkPool();
      if (!pkPool.length) return;
      pkCurrentSample = pkPool.pop();
      document.getElementById("pkImg").src = `/dataset/${pkCurrentSample.filepath}`;
      const verdictEl = document.getElementById("pkVerdict");
      verdictEl.style.display = "none";
      document.getElementById("btnPkInspect").style.display = "none";

      // 生成 1 个正确答案 + 3 个随机干扰项
      const distractors = CLASSES.filter(c => c.label !== pkCurrentSample.label)
        .sort(() => Math.random() - 0.5).slice(0, 3);
      const opts = [
        { label: pkCurrentSample.label, label_cn: pkCurrentSample.label_cn },
        ...distractors.map(d => ({ label: d.label, label_cn: d.label_cn }))
      ].sort(() => Math.random() - 0.5);

      const box = document.getElementById("pkOptions");
      box.innerHTML = "";
      opts.forEach(opt => {
        const btn = document.createElement("button");
        btn.className = "pk-opt";
        btn.textContent = opt.label_cn;
        btn.addEventListener("click", () => submitPkAnswer(opt.label, btn));
        box.appendChild(btn);
      });
    }

    async function submitPkAnswer(chosenLabel, clickedBtn) {
      const btns = Array.from(document.querySelectorAll(".pk-opt"));
      btns.forEach(b => b.disabled = true);
      const trueLbl = pkCurrentSample.label;
      const humanOk = chosenLabel === trueLbl;

      btns.forEach(b => {
        if (b.textContent === pkCurrentSample.label_cn) b.classList.add("correct");
      });
      if (!humanOk) clickedBtn.classList.add("wrong");

      // 同步让 ResNet18 回答同一题
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_filepath: pkCurrentSample.filepath })
      });
      const aiData = await res.json();
      const aiOk = aiData.pred_label === trueLbl;

      pkRounds += 1;
      if (humanOk) { pkHuman += 1; pkStreakCount += 1; playChime(); } else { pkStreakCount = 0; playTone(220, 0.2, 0, 0.05); }
      if (aiOk) pkAi += 1;

      document.getElementById("pkHumanScore").textContent = pkHuman;
      document.getElementById("pkAiScore").textContent = pkAi;
      document.getElementById("pkStreak").textContent = `${pkStreakCount} / ${pkRounds}`;

      const verdictEl = document.getElementById("pkVerdict");
      verdictEl.style.display = "block";
      verdictEl.innerHTML = `
        <strong>正确答案：${pkCurrentSample.label_cn}</strong><br/>
        🧑 你的判断：${humanOk ? "<span style='color:var(--mint);font-weight:800;'>答对啦 ✓</span>" : "<span style='color:var(--rose);font-weight:800;'>差一点 ✗</span>"}<br/>
        🤖 ResNet18：<strong>${aiData.pred_label_cn}</strong>（把握度 ${aiData.confidence.toFixed(1)}%，${aiOk ? "答对 ✓" : "答错 ✗"}）
      `;
      const inspectBtn = document.getElementById("btnPkInspect");
      inspectBtn.style.display = "inline-flex";
      inspectBtn.onclick = () => {
        switchTab("detect");
        heatmapOn = true;
        btnHeatmap.classList.add("active-on");
        predictDatasetPath(pkCurrentSample.filepath, pkCurrentSample);
      };
    }
    document.getElementById("btnPkNext").addEventListener("click", nextPkRound);

    // ================= 2D PCA 特征空间交互散点图 =================
    const BREED_COLORS = {
      husky: "#3b82f6", pembroke: "#f97316", golden_retriever: "#eab308", pug: "#8b5cf6",
      beagle: "#ef4444", samoyed: "#06b6d4", pomeranian: "#ec4899", chihuahua: "#84cc16",
      poodle: "#14b8a6", labrador: "#a16207"
    };
    let pcaCache = null;
    let pcaScreenPts = [];

    async function loadPcaData() {
      const res = await fetch("/api/pca");
      pcaCache = await res.json();
      if (pcaCache && pcaCache.points && pcaCache.points.length) {
        document.getElementById("pcaSubtitle").textContent =
          `ResNet18 512 维特征经 PCA 降维（PC1 ${pcaCache.pc1_var}% + PC2 ${pcaCache.pc2_var}%），300 张真实测试照片自动聚成 10 簇；悬停预览，点击任意圆点直接跳转识别！`;
        const leg = document.getElementById("pcaLegend");
        leg.innerHTML = CLASSES.map(c =>
          `<span class="pca-leg-item"><i class="pca-leg-dot" style="background:${BREED_COLORS[c.label]}"></i>${c.label_cn}</span>`
        ).join("");
      }
    }

    function drawPcaScatter() {
      if (!pcaCache || !pcaCache.points || !pcaCache.points.length) return;
      const stage = document.getElementById("pcaStage");
      const canvas = document.getElementById("pcaCanvas");
      const dpr = window.devicePixelRatio || 1;
      const W = stage.clientWidth || 720;
      const H = stage.clientHeight || 390;
      canvas.width = W * dpr;
      canvas.height = H * dpr;
      const ctx = canvas.getContext("2d");
      ctx.scale(dpr, dpr);

      ctx.clearRect(0, 0, W, H);
      // 柔和坐标参考网格
      ctx.strokeStyle = "rgba(140,122,107,0.14)";
      ctx.lineWidth = 1;
      for (let i = 1; i < 4; i++) {
        ctx.beginPath(); ctx.moveTo(0, (H * i) / 4); ctx.lineTo(W, (H * i) / 4); ctx.stroke();
        ctx.beginPath(); ctx.moveTo((W * i) / 4, 0); ctx.lineTo((W * i) / 4, H); ctx.stroke();
      }

      const pad = 34;
      pcaScreenPts = pcaCache.points.map(pt => {
        const sx = pad + ((pt.x + 1) / 2) * (W - pad * 2);
        const sy = pad + ((1 - pt.y) / 2) * (H - pad * 2);
        return { ...pt, sx, sy };
      });

      pcaScreenPts.forEach(pt => {
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, pt.is_correct ? 5.2 : 6.8, 0, Math.PI * 2);
        ctx.fillStyle = BREED_COLORS[pt.true_label] || "#f06d43";
        ctx.globalAlpha = 0.88;
        ctx.fill();
        ctx.globalAlpha = 1;
        if (!pt.is_correct) {
          ctx.lineWidth = 2.2;
          ctx.strokeStyle = "#e11d48";
          ctx.stroke();
        }
      });
    }

    const pcaCanvas = document.getElementById("pcaCanvas");
    const pcaTip = document.getElementById("pcaTip");
    let hoveredPcaPt = null;

    pcaCanvas.addEventListener("mousemove", (e) => {
      const rect = pcaCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      let best = null, bestD = 14;
      for (const pt of pcaScreenPts) {
        const d = Math.hypot(pt.sx - mx, pt.sy - my);
        if (d < bestD) { bestD = d; best = pt; }
      }
      hoveredPcaPt = best;
      if (best) {
        pcaTip.style.display = "flex";
        pcaTip.style.left = Math.min(rect.width - 210, Math.max(8, mx + 14)) + "px";
        pcaTip.style.top = Math.min(rect.height - 76, Math.max(8, my - 20)) + "px";
        pcaTip.innerHTML = `
          <img src="/dataset/${best.filepath}" alt="${best.true_label_cn}" />
          <div>
            <b>${best.true_label_cn}</b><br/>
            <span style="color:${best.is_correct ? "var(--mint)" : "var(--rose)"};font-weight:700;">
              预测：${best.pred_label_cn} (${best.confidence}%)
            </span>
          </div>
        `;
      } else {
        pcaTip.style.display = "none";
      }
    });
    pcaCanvas.addEventListener("mouseleave", () => { pcaTip.style.display = "none"; hoveredPcaPt = null; });
    pcaCanvas.addEventListener("click", () => {
      if (!hoveredPcaPt) return;
      const pt = hoveredPcaPt;
      switchTab("detect");
      predictDatasetPath(pt.filepath, { label: pt.true_label, label_cn: pt.true_label_cn });
      window.scrollTo({ top: 120, behavior: "smooth" });
      showToast(`已从 2D 特征空间定位到「${pt.true_label_cn}」样本`);
    });
    window.addEventListener("resize", () => {
      if (document.getElementById("panel-eval").classList.contains("active")) drawPcaScatter();
    });

    // ================= 误判边缘案例解剖台 =================
    async function loadErrorCases() {
      const res = await fetch("/api/errors");
      const data = await res.json();
      const grid = document.getElementById("errGrid");
      if (!data.errors || !data.errors.length) {
        grid.innerHTML = `<div style="color:var(--mint);font-weight:700;">测试集全对，暂无误判案例！</div>`;
        return;
      }
      grid.innerHTML = "";
      data.errors.forEach(item => {
        const card = document.createElement("div");
        card.className = "err-card";
        card.innerHTML = `
          <img src="/dataset/${item.filepath}" alt="${item.true_label_cn}" />
          <div class="err-meta">
            <div>真实：<strong style="color:var(--mint);">${item.true_label_cn}</strong></div>
            <div>误判：<strong style="color:var(--rose);">${item.pred_label_cn}</strong> (${(parseFloat(item.confidence)*100).toFixed(1)}%)</div>
          </div>
        `;
        card.addEventListener("click", () => {
          switchTab("detect");
          heatmapOn = true;
          btnHeatmap.classList.add("active-on");
          predictDatasetPath(item.filepath, { label: item.true_label, label_cn: item.true_label_cn });
          window.scrollTo({ top: 100, behavior: "smooth" });
          showToast(`🔬 已打开误判样本「${item.true_label_cn}」的 AI 视线热力图`);
        });
        grid.appendChild(card);
      });
    }

    // ================= 双图余弦相似度对比 =================
    const compareModal = document.getElementById("compareModal");
    const cmpFileA = document.getElementById("cmpFileA");
    const cmpFileB = document.getElementById("cmpFileB");
    let cmpPayloadA = null, cmpPayloadB = null;

    document.getElementById("btnOpenCompare").addEventListener("click", () => {
      compareModal.classList.add("open");
      if (!cmpPayloadA && !cmpPayloadB) pickRandomComparePair();
    });
    document.getElementById("btnCmpClose").addEventListener("click", () => compareModal.classList.remove("open"));
    compareModal.addEventListener("click", (e) => { if (e.target === compareModal) compareModal.classList.remove("open"); });

    document.getElementById("cmpSlotA").addEventListener("click", () => cmpFileA.click());
    document.getElementById("cmpSlotB").addEventListener("click", () => cmpFileB.click());

    cmpFileA.addEventListener("change", async () => {
      if (!cmpFileA.files || !cmpFileA.files[0]) return;
      const url = await readFileAsDataUrl(cmpFileA.files[0]);
      cmpPayloadA = { image_data: url };
      document.getElementById("cmpViewA").innerHTML = `<img src="${url}" alt="A" />`;
      document.getElementById("cmpLabelA").textContent = cmpFileA.files[0].name;
      cmpFileA.value = "";
      runCompareNow();
    });
    cmpFileB.addEventListener("change", async () => {
      if (!cmpFileB.files || !cmpFileB.files[0]) return;
      const url = await readFileAsDataUrl(cmpFileB.files[0]);
      cmpPayloadB = { image_data: url };
      document.getElementById("cmpViewB").innerHTML = `<img src="${url}" alt="B" />`;
      document.getElementById("cmpLabelB").textContent = cmpFileB.files[0].name;
      cmpFileB.value = "";
      runCompareNow();
    });

    async function pickRandomComparePair() {
      const res = await fetch("/api/samples?count=10");
      const data = await res.json();
      if (!data.samples || data.samples.length < 2) return;
      const [sa, sb] = data.samples;
      cmpPayloadA = { dataset_filepath: sa.filepath };
      cmpPayloadB = { dataset_filepath: sb.filepath };
      document.getElementById("cmpViewA").innerHTML = `<img src="/dataset/${sa.filepath}" alt="${sa.label_cn}" />`;
      document.getElementById("cmpLabelA").textContent = `测试样本 · ${sa.label_cn}`;
      document.getElementById("cmpViewB").innerHTML = `<img src="/dataset/${sb.filepath}" alt="${sb.label_cn}" />`;
      document.getElementById("cmpLabelB").textContent = `测试样本 · ${sb.label_cn}`;
      runCompareNow();
    }
    document.getElementById("btnCmpRandom").addEventListener("click", pickRandomComparePair);

    async function runCompareNow() {
      if (!cmpPayloadA || !cmpPayloadB) return;
      const box = document.getElementById("cmpResult");
      box.innerHTML = `<div style="color:var(--muted);font-size:13.5px;">⚡ 正在计算两张图的 512 维深度特征余弦相似度...</div>`;
      const res = await fetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ a: cmpPayloadA, b: cmpPayloadB })
      });
      const d = await res.json();
      if (!res.ok) { box.innerHTML = `<div style="color:var(--rose);">对比出错：${d.error}</div>`; return; }
      document.getElementById("cmpLabelA").textContent = d.a.is_dog === false
        ? `🚫 非犬类 (${d.a.detected_object || "其他物体"})`
        : `AI 识别：${d.a.pred_label_cn} (${d.a.confidence}%)`;
      document.getElementById("cmpLabelB").textContent = d.b.is_dog === false
        ? `🚫 非犬类 (${d.b.detected_object || "其他物体"})`
        : `AI 识别：${d.b.pred_label_cn} (${d.b.confidence}%)`;
      box.innerHTML = `
        <div class="cmp-score">特征相似度 ${d.similarity.toFixed(1)}%</div>
        <div style="margin-top:6px;font-size:13px;color:var(--ink-2);font-weight:600;">${d.verdict}</div>
      `;
      playChime();
    }

    btnCopyRes.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!lastResultData) return;
      const txt = lastResultData.is_dog === false
        ? `🐾 毛孩子图鉴检测结果：非犬类物体（含狗概率 ${lastResultData.dog_score}%，AI 觉得更像：${lastResultData.detected_object || "其他物体"}）`
        : `🐾 毛孩子图鉴识别结果：${lastResultData.pred_label_cn}（把握度 ${lastResultData.confidence.toFixed(1)}%）· ${lastResultData.vibe || ""}`;
      try {
        await navigator.clipboard.writeText(txt);
        showToast("📋 已复制识别结果文案，可直接发给好友！");
        playTone(720, 0.12, 0, 0.04);
      } catch (err) {
        showToast("复制失败，请手动选中复制");
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        lightbox.classList.remove("open");
        compareModal.classList.remove("open");
      }
    });

    btnRefresh.addEventListener("click", loadSamples);
    renderBreedChips();
    loadSamples();
    loadEvalAndDex();
    loadPcaData();
    loadErrorCases();
  </script>
</body>
</html>
"""


class DogWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            body = build_html_page().encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/summary":
            self._send_json(EVAL_SUMMARY)
            return

        if path == "/api/pca":
            self._send_json(PCA_DATA)
            return

        if path == "/api/errors":
            self._send_json({"errors": ERROR_CASES})
            return

        if path == "/api/samples":
            qs = parse_qs(parsed.query)
            count = min(max(int(qs.get("count", ["10"])[0]), 1), 30)
            breed = qs.get("breed", [""])[0].strip()

            if breed and breed in CLASS_NAMES:
                pool = [r for r in TEST_RECORDS if r["label"] == breed]
                picked = random.sample(pool, min(count, len(pool)))
                self._send_json({"samples": picked})
                return

            by_cls: dict[str, list[dict[str, str]]] = {c: [] for c in CLASS_NAMES}
            for r in TEST_RECORDS:
                if r["label"] in by_cls:
                    by_cls[r["label"]].append(r)
            picked: list[dict[str, str]] = []
            per_cls = max(1, count // len(CLASS_NAMES))
            for cname in CLASS_NAMES:
                pool = by_cls[cname]
                if pool:
                    picked.extend(random.sample(pool, min(per_cls, len(pool))))
            random.shuffle(picked)
            self._send_json({"samples": picked[:count]})
            return

        if path.startswith("/dataset/"):
            rel = unquote(path[len("/dataset/") :]).lstrip("/\\")
            target = (DATASET_DIR / rel).resolve()
            if not str(target).startswith(str(DATASET_DIR.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            raw = target.read_bytes()
            ctype = "image/jpeg" if target.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def _open_image_from_payload(self, payload: dict) -> Image.Image:
        if "dataset_filepath" in payload:
            rel = str(payload["dataset_filepath"]).lstrip("/\\")
            target = (DATASET_DIR / rel).resolve()
            if not str(target).startswith(str(DATASET_DIR.resolve())) or not target.is_file():
                raise ValueError("找不到指定的测试集图片")
            return Image.open(target)
        if "image_data" in payload:
            data_url = str(payload["image_data"])
            b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
            return Image.open(io.BytesIO(base64.b64decode(b64)))
        raise ValueError("缺少图片数据")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/predict", "/api/compare"):
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))

            if parsed.path == "/api/compare":
                img_a = self._open_image_from_payload(payload.get("a") or {})
                img_b = self._open_image_from_payload(payload.get("b") or {})
                self._send_json(run_compare(img_a, img_b))
                return

            img = self._open_image_from_payload(payload)
            result = run_prediction(img)
            self._send_json(result)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def find_free_port(start_port: int = 8080) -> int:
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="毛孩子图鉴 - 真实犬种图像模式识别本地网页")
    parser.add_argument("--port", type=int, default=8080, help="起始监听端口（默认 8080）")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    args = parser.parse_args()

    port = find_free_port(args.port)
    server = ThreadingHTTPServer(("127.0.0.1", port), DogWebHandler)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"

    print("============================================================")
    print("  毛孩子图鉴 · 真实犬种模式识别实验室（大优化版）已启动！")
    print(f"  访问地址：{url}")
    print("  提示：保持此窗口开启即可使用；按 Ctrl+C 或关闭窗口停止服务。")
    print("============================================================")

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
