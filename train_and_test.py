"""
第六次课程任务 - 真实犬种模式识别模型训练与测试脚本
模型方案：深度学习迁移学习（预训练 ResNet18 卷积特征提取 + 自定义分类头）
任务：4 类真实犬种照片分类（哈士奇、柯基犬、金毛寻回犬、巴哥犬）
数据集：共 400 张真实照片，训练集 200 张 : 测试集 200 张 = 5:5
输出交付：
  1. dog_breed_classifier.pt   - 训练好的分类头权重（供网页和单图检测加载）
  2. test_predictions.csv      - 测试集 200 张真实照片的逐条预测结果与置信度
  3. test_accuracy_summary.txt - 测试集最终预测精度、各类别指标与混淆矩阵
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.models import ResNet18_Weights

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "dog_breed_classifier.pt"

CLASS_NAMES = [
    "husky",
    "pembroke",
    "golden_retriever",
    "pug",
    "beagle",
    "samoyed",
    "pomeranian",
    "chihuahua",
    "poodle",
    "labrador",
]
CLASS_CN_MAP = {
    "husky": "哈士奇",
    "pembroke": "柯基犬",
    "golden_retriever": "金毛寻回犬",
    "pug": "巴哥犬",
    "beagle": "比格犬",
    "samoyed": "萨摩耶",
    "pomeranian": "博美犬",
    "chihuahua": "吉娃娃",
    "poodle": "贵宾犬",
    "labrador": "拉布拉多",
}


def build_feature_extractor(device: torch.device) -> tuple[nn.Module, object]:
    """加载预训练 ResNet18，去掉最后的全连接层作为 512 维深度视觉特征提取器。"""
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone.eval()
    backbone.to(device)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone, preprocess


@torch.no_grad()
def extract_split_features(
    csv_path: Path,
    backbone: nn.Module,
    preprocess,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, str]]]:
    """批量读取图像并提取 512 维 ResNet18 深度特征。"""
    records: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))

    all_feats: list[torch.Tensor] = []
    all_labels: list[int] = []

    for start in range(0, len(records), batch_size):
        batch_rows = records[start : start + batch_size]
        imgs = []
        for row in batch_rows:
            img_path = DATASET_DIR / row["filepath"]
            img = Image.open(img_path).convert("RGB")
            imgs.append(preprocess(img))
            all_labels.append(int(row["label_id"]))
        x = torch.stack(imgs).to(device)
        feats = backbone(x).cpu()
        all_feats.append(feats)

    return torch.cat(all_feats, dim=0), torch.tensor(all_labels, dtype=torch.long), records


class DogBreedHead(nn.Module):
    """自定义犬种分类头（LayerNorm + Dropout + Linear）。"""

    def __init__(self, in_dim: int = 512, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.3),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备：{device}")

    print("1. 正在加载预训练 ResNet18 特征提取器...")
    backbone, preprocess = build_feature_extractor(device)

    print("2. 正在提取训练集（300 张）与测试集（300 张）深度特征...")
    X_train, y_train, _ = extract_split_features(DATASET_DIR / "train_labels.csv", backbone, preprocess, device)
    X_test, y_test, test_records = extract_split_features(DATASET_DIR / "test_labels.csv", backbone, preprocess, device)
    print(f"   特征提取完成：训练集 {tuple(X_train.shape)}，测试集 {tuple(X_test.shape)}")

    print("\n3. 正在训练犬种分类头（AdamW + 交叉熵损失）...")
    head = DogBreedHead(in_dim=X_train.shape[1], num_classes=len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    X_train_d = X_train.to(device)
    y_train_d = y_train.to(device)

    epochs = 60
    batch_size = 32
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(X_train_d.size(0), device=device)
        for start in range(0, X_train_d.size(0), batch_size):
            idx = perm[start : start + batch_size]
            logits = head(X_train_d[idx])
            loss = criterion(logits, y_train_d[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch in (1, 10, 20, 40, epochs):
            head.eval()
            with torch.no_grad():
                tr_logits = head(X_train_d)
                tr_loss = criterion(tr_logits, y_train_d).item()
                tr_acc = (tr_logits.argmax(dim=1) == y_train_d).float().mean().item() * 100.0
            print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}%")

    # 保存分类头权重
    torch.save(
        {
            "state_dict": head.cpu().state_dict(),
            "in_dim": int(X_train.shape[1]),
            "class_names": CLASS_NAMES,
            "class_cn_map": CLASS_CN_MAP,
        },
        MODEL_PATH,
    )
    print(f"\n模型权重已保存至：{MODEL_PATH}")

    print("\n4. 正在 300 张真实测试集照片上进行预测与评估...")
    head.eval()
    with torch.no_grad():
        logits = head(X_test)
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)
        confidences = probs[np.arange(len(y_test)), preds]

    y_true = y_test.numpy()
    correct_count = int(np.sum(preds == y_true))
    total_count = int(len(y_true))
    accuracy = correct_count / total_count * 100.0

    # 保存逐条测试集预测结果
    pred_csv_path = BASE_DIR / "test_predictions.csv"
    with pred_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "filepath",
                "true_label",
                "true_label_cn",
                "pred_label",
                "pred_label_cn",
                "confidence",
                "is_correct",
            ],
        )
        writer.writeheader()
        for row, pred_id, conf in zip(test_records, preds, confidences):
            pred_label = CLASS_NAMES[int(pred_id)]
            is_correct = int(pred_id) == int(row["label_id"])
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "filepath": row["filepath"],
                    "true_label": row["label"],
                    "true_label_cn": row["label_cn"],
                    "pred_label": pred_label,
                    "pred_label_cn": CLASS_CN_MAP[pred_label],
                    "confidence": f"{float(conf):.4f}",
                    "is_correct": "正确" if is_correct else "错误",
                }
            )

    # 计算混淆矩阵与各类别精度
    num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, preds):
        cm[int(t), int(p)] += 1

    lines = [
        "================ 第六次课程任务：真实犬种模式识别测试集评估结果 ================",
        "任务名称：真实犬种图像分类（10 类：哈士奇、柯基、金毛、巴哥、比格、萨摩耶、博美、吉娃娃、贵宾、拉布拉多）",
        "数据来源：Stanford Dogs Dataset（真实自然拍摄彩色照片）",
        f"数据集规模：共 {len(y_train) + len(y_test)} 张照片（训练集 {len(y_train)} 张 : 测试集 {len(y_test)} 张 = 5:5）",
        "模型方案：深度学习迁移学习（预训练 ResNet18 512 维视觉特征 + 自定义分类头）",
        "",
        f"最终测试集预测精度：{accuracy:.2f}% ({correct_count} / {total_count})",
        f"任务达标判定（要求 ≥ 90%）：{'达标' if accuracy >= 90.0 else '未达标'}",
        "",
        "【各犬种测试精度】",
    ]
    for i, cname in enumerate(CLASS_NAMES):
        cls_total = int(cm[i].sum())
        cls_correct = int(cm[i, i])
        cls_acc = cls_correct / cls_total * 100.0 if cls_total > 0 else 0.0
        lines.append(f"  - {cname:<17} ({CLASS_CN_MAP[cname]}): {cls_acc:6.2f}% ({cls_correct}/{cls_total})")

    lines.append("")
    lines.append("【混淆矩阵（行=真实犬种，列=预测犬种）】")
    header = f"{'真实\\预测':<18}" + "".join(f"{c:<18}" for c in CLASS_NAMES)
    lines.append(header)
    for i, cname in enumerate(CLASS_NAMES):
        row_str = f"{cname:<18}" + "".join(f"{cm[i, j]:<18d}" for j in range(num_classes))
        lines.append(row_str)

    summary_text = "\n".join(lines) + "\n"
    summary_path = BASE_DIR / "test_accuracy_summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")

    print("\n" + summary_text)
    print(f"预测结果已保存至：{pred_csv_path}")
    print(f"精度汇总已保存至：{summary_path}")


if __name__ == "__main__":
    main()
