from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score


def load_stack(folder: Path, max_files: int | None = 500) -> np.ndarray:
    """Load up to `max_files` RGBA images as float32 array of shape [N, H, W, 4] in [0, 1]."""
    files = sorted(folder.glob("*.png"))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No PNG files found in {folder}")

    arrays = []
    for p in files:
        with Image.open(p) as img:
            arrays.append(np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0)
    return np.stack(arrays, axis=0)


def region_stats(name: str, patch_a: np.ndarray, patch_b: np.ndarray) -> None:
    """Compare mean RGBA and L2 difference between two [N, H, W, 4] stacks."""
    mean_a = patch_a.mean(axis=(0, 1, 2))
    mean_b = patch_b.mean(axis=(0, 1, 2))
    diff = np.abs(mean_b - mean_a)
    print(f"[{name}]")
    print(f"  Real (0) mean RGBA: R={mean_a[0]:.4f}, G={mean_a[1]:.4f}, B={mean_a[2]:.4f}, A={mean_a[3]:.4f}")
    print(f"  Fake (1) mean RGBA: R={mean_b[0]:.4f}, G={mean_b[1]:.4f}, B={mean_b[2]:.4f}, A={mean_b[3]:.4f}")
    print(f"  |Fake - Real| delta: R={diff[0]:.4f}, G={diff[1]:.4f}, B={diff[2]:.4f}, A={diff[3]:.4f}")


def main() -> None:
    data_dir = Path("./output")
    max_files = 500  # Increase or set to None for full dataset

    real = load_stack(data_dir / "vul2image_real", max_files=max_files)
    fake = load_stack(data_dir / "vul2image_fake", max_files=max_files)

    # Full image region comparison
    region_stats("Full Image", real, fake)

    # Outer 20px border vs. interior comparison
    b = 20
    real_border = np.concatenate([
        real[:, :b, :, :].reshape(len(real), -1, 4),
        real[:, -b:, :, :].reshape(len(real), -1, 4),
        real[:, b:-b, :b, :].reshape(len(real), -1, 4),
        real[:, b:-b, -b:, :].reshape(len(real), -1, 4),
    ], axis=1)
    fake_border = np.concatenate([
        fake[:, :b, :, :].reshape(len(fake), -1, 4),
        fake[:, -b:, :, :].reshape(len(fake), -1, 4),
        fake[:, b:-b, :b, :].reshape(len(fake), -1, 4),
        fake[:, b:-b, -b:, :].reshape(len(fake), -1, 4),
    ], axis=1)
    region_stats("Outer 20px Border", real_border[:, None, :, :], fake_border[:, None, :, :])
    region_stats("Inner Region", real[:, b:-b, b:-b, :], fake[:, b:-b, b:-b, :])

    # Save visual difference heatmap of mean Blue channel (|mean_fake_B - mean_real_B|)
    blue_diff = np.abs(fake[:, :, :, 2].mean(axis=0) - real[:, :, :, 2].mean(axis=0))
    norm_diff = (blue_diff / (blue_diff.max() + 1e-8) * 255).astype(np.uint8)
    out_img = Path("./checkpoint/blue_channel_diff.png")
    out_img.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(norm_diff).save(out_img)
    print(f"\nSaved normalized mean Blue difference map to {out_img} (max delta={blue_diff.max():.4f})")

    # Simple blue-mean separability check (ROC-AUC using only mean blue per image)
    y_true = np.array([0] * len(real) + [1] * len(fake))
    blue_scores = np.concatenate([real[:, :, :, 2].mean(axis=(1, 2)), fake[:, :, :, 2].mean(axis=(1, 2))])
    auc = roc_auc_score(y_true, blue_scores)
    print(f"ROC-AUC using mean Blue channel alone: {auc:.4f}")


if __name__ == "__main__":
    main()
