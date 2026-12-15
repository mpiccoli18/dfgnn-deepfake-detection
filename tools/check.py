from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image


def summarize_folder(folder: Path, max_files: Optional[int] = 1500):
    files = sorted(folder.glob("*.png"))
    if max_files is not None:
        files = files[:max_files]

    widths, heights, sizes_kb = [], [], []
    means, stds, white_fracs, zero_fracs = [], [], [], []

    for p in files:
        sizes_kb.append(p.stat().st_size / 1024.0)
        with Image.open(p) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            means.append(arr.mean())
            stds.append(arr.std())
            # Near-white background fraction (e.g., all RGB channels > 0.98)
            white_fracs.append((arr.min(axis=-1) > 0.98).mean())
            zero_fracs.append((arr == 0.0).mean())

    print(f"=== {folder} (n={len(files)}) ===")
    print(f"  File size (KB) : mean={np.mean(sizes_kb):.2f}, std={np.std(sizes_kb):.2f}, min={np.min(sizes_kb):.2f}, max={np.max(sizes_kb):.2f}")
    print(f"  Dimensions (WxH): unique={set(zip(widths, heights))}")
    print(f"  Pixel mean     : mean={np.mean(means):.4f}, std={np.std(means):.4f}")
    print(f"  Pixel std      : mean={np.mean(stds):.4f}, std={np.std(stds):.4f}")
    print(f"  Near-white frac: mean={np.mean(white_fracs):.4f}, std={np.std(white_fracs):.4f}")
    print(f"  Exact-zero frac: mean={np.mean(zero_fracs):.4f}, std={np.std(zero_fracs):.4f}")


if __name__ == "__main__":
    base = Path("./output")
    summarize_folder(base / "vul2image_real")
    summarize_folder(base / "vul2image_fake")
