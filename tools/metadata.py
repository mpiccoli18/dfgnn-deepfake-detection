from __future__ import annotations
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image


def summarize_folder(folder: Path, max_files: int | None = None):
    files = sorted(folder.glob("*.png"))
    if max_files is not None:
        files = files[:max_files]

    sizes = Counter()
    modes = Counter()
    channel_sums = np.zeros(3, dtype=np.float64)
    channel_sq_sums = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for p in files:
        with Image.open(p) as img:
            sizes[img.size] += 1  # (width, height)
            modes[img.mode] += 1
            arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0

        h, w, _ = arr.shape
        pixels = h * w
        total_pixels += pixels
        channel_sums += arr.sum(axis=(0, 1))
        channel_sq_sums += np.square(arr).sum(axis=(0, 1))

    mean = channel_sums / max(1, total_pixels)
    var = np.maximum(0.0, (channel_sq_sums / max(1, total_pixels)) - np.square(mean))
    std = np.sqrt(var)

    return {
        "count": len(files),
        "sizes": sizes,
        "modes": modes,
        "mean_rgb": mean,
        "std_rgb": std,
    }


def print_report(name: str, stats: dict):
    print(f"=== {name} (n={stats['count']}) ===")
    print("Modes:", dict(stats["modes"]))
    print("Top (W, H) sizes:", stats["sizes"].most_common(5))
    m = stats["mean_rgb"]
    s = stats["std_rgb"]
    print(f"Mean RGB [0..1]: R={m[0]:.4f}, G={m[1]:.4f}, B={m[2]:.4f}")
    print(f"Std  RGB [0..1]: R={s[0]:.4f}, G={s[1]:.4f}, B={s[2]:.4f}\n")


def main():
    data_dir = Path("./output")
    # Set max_files=500 for a quick spot check on large datasets, or None for all files
    max_files = 1000

    real_stats = summarize_folder(data_dir / "vul2image_real", max_files=max_files)
    fake_stats = summarize_folder(data_dir / "vul2image_fake", max_files=max_files)

    print_report("vul2image_real (0)", real_stats)
    print_report("vul2image_fake (1)", fake_stats)


if __name__ == "__main__":
    main()
