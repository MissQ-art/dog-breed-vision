"""
第六次课程任务 - 10 种真实犬种数据集构建脚本
数据来源：Stanford Dogs Dataset（通过开源 Dog CEO API 获取真实自然拍摄照片）
类别（10 种常见热门犬种）：
  0 - husky            : 哈士奇
  1 - pembroke         : 柯基犬
  2 - golden_retriever : 金毛寻回犬
  3 - pug              : 巴哥犬
  4 - beagle           : 比格犬
  5 - samoyed          : 萨摩耶
  6 - pomeranian       : 博美犬
  7 - chihuahua        : 吉娃娃
  8 - poodle           : 贵宾犬
  9 - labrador         : 拉布拉多

数据集划分：
  - 训练集 dataset/train/ : 每类 30 张，共 300 张 + train_labels.csv
  - 测试集 dataset/test/  : 每类 30 张，共 300 张 + test_labels.csv
  - 总计 600 张（≥ 300），严格 5:5 划分，且分开存放
  - 额外在 `网络测试图片/` 保存 20 张未参与训练和测试的真实狗狗照片（每类 2 张）
"""

from __future__ import annotations

import csv
import io
import json
import random
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
EXTRA_DIR = BASE_DIR / "网络测试图片"

BREEDS = [
    ("husky", "husky", "哈士奇", 0),
    ("pembroke", "pembroke", "柯基犬", 1),
    ("golden_retriever", "retriever/golden", "金毛寻回犬", 2),
    ("pug", "pug", "巴哥犬", 3),
    ("beagle", "beagle", "比格犬", 4),
    ("samoyed", "samoyed", "萨摩耶", 5),
    ("pomeranian", "pomeranian", "博美犬", 6),
    ("chihuahua", "chihuahua", "吉娃娃", 7),
    ("poodle", "poodle/toy", "贵宾犬", 8),
    ("labrador", "labrador", "拉布拉多", 9),
]

TRAIN_PER_CLASS = 30
TEST_PER_CLASS = 30
EXTRA_PER_CLASS = 2
MAX_IMAGE_SIDE = 512

HEADERS = {"User-Agent": "DogBreedPatternRecognitionTask/1.0 (educational)"}


def fetch_breed_urls(api_slug: str) -> list[str]:
    url = f"https://dog.ceo/api/breed/{api_slug}/images"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("status") != "success":
        raise RuntimeError(f"获取犬种 {api_slug} 列表失败：{data}")
    return list(data["message"])


def download_and_validate(url: str) -> tuple[str, Image.Image | None]:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = img.size
        if min(w, h) < 64:
            return url, None
        if max(w, h) > MAX_IMAGE_SIDE:
            img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        return url, img
    except Exception:
        return url, None


def download_breed_images(class_name: str, api_slug: str, needed: int, rng: random.Random) -> list[Image.Image]:
    urls = fetch_breed_urls(api_slug)
    rng.shuffle(urls)

    images: list[Image.Image] = []
    batch_size = needed + 18
    offset = 0
    while len(images) < needed and offset < len(urls):
        batch = urls[offset : offset + batch_size]
        offset += batch_size
        with ThreadPoolExecutor(max_workers=14) as pool:
            futures = [pool.submit(download_and_validate, u) for u in batch]
            for fut in as_completed(futures):
                _, img = fut.result()
                if img is not None:
                    images.append(img)
                    if len(images) >= needed:
                        break
        batch_size = max(15, needed - len(images) + 10)

    if len(images) < needed:
        raise RuntimeError(f"犬种 {class_name} 仅成功下载 {len(images)}/{needed} 张图片")
    return images[:needed]


def main(seed: int = 2026) -> None:
    rng = random.Random(seed)

    # 清理旧数据集目录，确保文件数量精确一致
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    if EXTRA_DIR.exists():
        shutil.rmtree(EXTRA_DIR)
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, str | int]] = []
    test_rows: list[dict[str, str | int]] = []

    needed_per_class = TRAIN_PER_CLASS + TEST_PER_CLASS + EXTRA_PER_CLASS

    for class_name, api_slug, class_cn, label_id in BREEDS:
        print(f"正在下载真实照片：{class_cn} ({class_name})，目标 {needed_per_class} 张...")
        imgs = download_breed_images(class_name, api_slug, needed_per_class, rng)

        train_imgs = imgs[:TRAIN_PER_CLASS]
        test_imgs = imgs[TRAIN_PER_CLASS : TRAIN_PER_CLASS + TEST_PER_CLASS]
        extra_imgs = imgs[TRAIN_PER_CLASS + TEST_PER_CLASS :]

        train_dir = DATASET_DIR / "train" / class_name
        train_dir.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(train_imgs, start=1):
            fname = f"{class_name}_train_{idx:03d}.jpg"
            img.save(train_dir / fname, format="JPEG", quality=90)
            train_rows.append(
                {
                    "sample_id": f"train_{class_name}_{idx:03d}",
                    "filepath": f"train/{class_name}/{fname}",
                    "label": class_name,
                    "label_cn": class_cn,
                    "label_id": label_id,
                }
            )

        test_dir = DATASET_DIR / "test" / class_name
        test_dir.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(test_imgs, start=1):
            fname = f"{class_name}_test_{idx:03d}.jpg"
            img.save(test_dir / fname, format="JPEG", quality=90)
            test_rows.append(
                {
                    "sample_id": f"test_{class_name}_{idx:03d}",
                    "filepath": f"test/{class_name}/{fname}",
                    "label": class_name,
                    "label_cn": class_cn,
                    "label_id": label_id,
                }
            )

        for idx, img in enumerate(extra_imgs, start=1):
            fname = f"{class_cn}_{class_name}_demo_{idx:02d}.jpg"
            img.save(EXTRA_DIR / fname, format="JPEG", quality=90)

        print(f"  -> 完成：{class_cn}（训练 {len(train_imgs)} 张 + 测试 {len(test_imgs)} 张 + 额外演示 {len(extra_imgs)} 张）")

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)

    for split_name, rows in (("train", train_rows), ("test", test_rows)):
        csv_path = DATASET_DIR / f"{split_name}_labels.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["sample_id", "filepath", "label", "label_cn", "label_id"],
            )
            writer.writeheader()
            writer.writerows(rows)

    print(
        f"\n10 类真实犬种数据集构建完成！共 {len(train_rows) + len(test_rows)} 张"
        f"（训练集 {len(train_rows)} 张 : 测试集 {len(test_rows)} 张 = 5:5），"
        f"另在 `{EXTRA_DIR.name}/` 保存了 {len(BREEDS) * EXTRA_PER_CLASS} 张未见演示图。"
    )


if __name__ == "__main__":
    main()
