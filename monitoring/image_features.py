
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageStat, ImageFilter


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_image_features(image_path):
    """Extract image-level quality and appearance features."""

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")

            width, height = image.size
            rgb_stats = ImageStat.Stat(image)
            gray = image.convert("L")
            gray_stats = ImageStat.Stat(gray)

            edges = gray.filter(ImageFilter.FIND_EDGES)
            edge_stats = ImageStat.Stat(edges)

            return {
                "image_name": image_path.name,
                "width": width,
                "height": height,
                "aspect_ratio": width / height if height else 0,
                "brightness": float(np.mean(gray)),
                "contrast": float(gray_stats.stddev[0]),
                "red_mean": float(rgb_stats.mean[0]),
                "green_mean": float(rgb_stats.mean[1]),
                "blue_mean": float(rgb_stats.mean[2]),
                "sharpness": float(edge_stats.mean[0]),
                "file_size_kb": image_path.stat().st_size / 1024,
            }

    except Exception as error:
        print(f"Could not process {image_path}: {error}")
        return None


def extract_dataset_features(image_folder):
    """Extract features from all images in a folder."""

    image_folder = Path(image_folder)

    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder not found: {image_folder}")

    image_files = sorted(
        p for p in image_folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    records = []

    for image_path in image_files:
        features = extract_image_features(image_path)

        if features is not None:
            records.append(features)

    if not records:
        raise ValueError(f"No readable images found in {image_folder}")

    return pd.DataFrame(records)
