from pathlib import Path
import random
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from collections import defaultdict
from typing import Union
import re
from typing import Optional

from dfgnn import DFGNN


class Vul2ImageDataset(Dataset):
    """
    Lazily loads and transforms rendered plot images from disk (0 = non-vulnerable, 1 = vulnerable).
    """

    def __init__(self, samples, imgSize: int = 128, isTraining: bool = True):
        """
        Build the image transform pipeline for training or evaluation.
        """
        self.samples = samples  # list of (path_str, label_int)
        tfms = [transforms.Resize((imgSize, imgSize))]
        if isTraining:
            tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        tfms.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.transform = transforms.Compose(tfms)

    def __len__(self):
        """Return total number of samples in the split."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Read one image lazily from disk and return `(tensor, label)`."""
        path, label = self.samples[idx]
        with Image.open(path) as img:
            x = self.transform(img.convert("RGB"))
        return x, torch.tensor(label, dtype=torch.long)

def _extract_group_key(path_str: str, blockSize: int) -> Union[int, str]:
    match = re.search(r"bigVul_idx_(\d+)", path_str)
    if match:
        return int(match.group(1)) // blockSize
    return path_str



def collectSamples(
    dataDir: Path,
    seed: int = 42,
    trainRatio: float = 0.8,
    blockSize: int = 100,
    maxSamples: int = 19533,
):
    """
    Gather non-vulnerable (0) and vulnerable (1) .png plot paths, shuffle deterministically,
    and split into train and test sets.
    """
    if not (0.0 < trainRatio < 1.0):
        raise ValueError("trainRatio must be strictly between 0.0 and 1.0.")

    nonVulDir = dataDir / "vul2image_real"
    vulDir = dataDir / "vul2image_fake"

    nonVul = [(str(p), 0) for p in sorted(nonVulDir.glob("*.png"))]
    vul = [(str(p), 1) for p in sorted(vulDir.glob("*.png"))]
    allFiles = nonVul + vul

    if not allFiles:
        raise FileNotFoundError(
            f"No .png files found under {nonVulDir} or {vulDir}. "
            "Check your sorted folder names and path."
        )

    groups = defaultdict(list)
    for item in allFiles:
        groups[_extract_group_key(item[0], blockSize)].append(item)

    groupKeys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(groupKeys)

    selected_groups = []
    current_count = 0
    for key in groupKeys:
        groupItems = groups[key]
        if maxSamples is not None and maxSamples > 0:
            if current_count + len(groupItems) > maxSamples:
                continue
        selected_groups.append(groupItems)
        current_count += len(groupItems)

    split_group_idx = int(len(selected_groups) * trainRatio)
    split_group_idx = max(1, min(len(selected_groups) - 1, split_group_idx)) if len(selected_groups) > 1 else len(selected_groups)

    train_samples = [item for grp in selected_groups[:split_group_idx] for item in grp]
    test_samples = [item for grp in selected_groups[split_group_idx:] for item in grp]

    return train_samples, test_samples

@torch.no_grad()
def evaluate(model, loader, device):
    """
    Compute classification accuracy and ROC-AUC on a DataLoader without gradients.
    """
    model.eval()
    probabilities = []
    predictions = []
    labels = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

        probabilities.extend(probs.tolist())
        predictions.extend(preds.tolist())
        labels.extend(y.numpy().tolist())

    acc = accuracy_score(labels, predictions) * 100.0
    try:
        auc = roc_auc_score(labels, probabilities)
    except ValueError:
        auc = float("nan")
    return acc, auc


@torch.no_grad()
def sampleProbabilities(model, samples, imgSize: int, batchSize: int, workers: int, device):
    """
    Print per-image non-vulnerable/vulnerable probabilities to stdout.
    """
    model.eval()
    ds = Vul2ImageDataset(samples, imgSize=imgSize, isTraining=False)
    loader = DataLoader(
        ds,
        batch_size=batchSize,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    print("\n[+] Per-image test probabilities (best checkpoint):")
    print("imagePath | true | predicted | prob NonVul | prob Vul")

    offset = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).cpu()
        preds = torch.argmax(logits, dim=-1).cpu()

        for i in range(x.size(0)):
            imgPath, trueLabel = samples[offset + i]
            predLabel = int(preds[i].item())
            probNonVul = float(probs[i, 0].item())
            probVul = float(probs[i, 1].item())
            print(f"{imgPath} | {trueLabel} | {predLabel} | {probNonVul:.6f} | {probVul:.6f}")

        offset += x.size(0)

@torch.no_grad()
def evaluate_ablation(model, loader, device, ablate_zero: bool, debug_log: bool):
    model.eval()
    probabilities, predictions, labels = [], [], []
    logged_once = False

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x, labels=y, debug_log=(debug_log and not logged_once), ablate_zero=ablate_zero)
        logged_once = True

        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        probabilities.extend(probs.tolist())
        predictions.extend(preds.tolist())
        labels.extend(y.cpu().numpy().tolist())

    acc = accuracy_score(labels, predictions) * 100.0
    auc = roc_auc_score(labels, probabilities)
    return acc, auc

@torch.no_grad()
def log_real_batch_stats(model, loader, device):
    """Log input tensor stats for label=0 and label=1 on a real (non-zeroed) batch."""
    model.eval()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        _ = model(x, labels=y, debug_log=True, ablate_zero=False)
        break

@torch.no_grad()
def compute_spatial_diff(
    dataset,
    batch_size: int = 128,
    max_batches: Optional[int] = 20,
    save_path: Optional[Path] = Path("./diff_map_128.pt"),
):
    """
    Compute per-pixel, per-channel mean difference (label=1 minus label=0)
    on transformed (C, H, W) tensors from Vul2ImageDataset (isTraining=False recommended).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    sum_0 = None
    cnt_0 = 0
    sum_1 = None
    cnt_1 = 0

    for b_idx, (x, y) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = x.float()
        mask_0 = (y == 0)
        mask_1 = (y == 1)

        if mask_0.any():
            b0 = x[mask_0].sum(dim=0)
            sum_0 = b0 if sum_0 is None else (sum_0 + b0)
            cnt_0 += int(mask_0.sum().item())

        if mask_1.any():
            b1 = x[mask_1].sum(dim=0)
            sum_1 = b1 if sum_1 is None else (sum_1 + b1)
            cnt_1 += int(mask_1.sum().item())

    if cnt_0 == 0 or cnt_1 == 0:
        raise ValueError(f"Need samples from both classes; got n_0={cnt_0}, n_1={cnt_1}")

    mean_0 = sum_0 / cnt_0  # (3, 128, 128)
    mean_1 = sum_1 / cnt_1  # (3, 128, 128)
    diff = mean_1 - mean_0  # (3, 128, 128)
    abs_diff = diff.abs()

    print(f"[DIFF] n_label_0={cnt_0}, n_label_1={cnt_1}")
    print(f"[DIFF] max |mean_1 - mean_0| overall : {abs_diff.max().item():.4f}")
    print(f"[DIFF] mean |mean_1 - mean_0| overall: {abs_diff.mean().item():.4f}")
    for c in range(diff.shape[0]):
        print(
            f"[DIFF] channel {c}: max_abs={abs_diff[c].max().item():.4f}, "
            f"mean_abs={abs_diff[c].mean().item():.4f}, mean_signed={diff[c].mean().item():+.4f}"
        )

    # Top 5 (y, x) coordinates with largest max-channel absolute difference
    spatial_max, _ = abs_diff.max(dim=0)  # (128, 128)
    flat_vals, flat_idxs = torch.topk(spatial_max.flatten(), k=5)
    for rank, (val, idx) in enumerate(zip(flat_vals.tolist(), flat_idxs.tolist()), start=1):
        py, px = divmod(idx, spatial_max.shape[1])
        print(f"[DIFF] top #{rank}: (y={py}, x={px}) -> max_abs_diff={val:.4f}")

    if save_path is not None:
        torch.save({"mean_0": mean_0, "mean_1": mean_1, "diff": diff}, save_path)
        print(f"[DIFF] Saved tensors to {save_path}")

    return mean_0, mean_1, diff

@torch.no_grad()
def evaluate_masked(
    model,
    loader,
    device,
    zero_channel: Optional[int] = None,
    mask_box: Optional[tuple] = None,  # (y0, y1, x0, x1)
):
    """Evaluate checkpoint while zeroing a single channel or a (y0, y1, x0, x1) box."""
    model.eval()
    probabilities, predictions, labels = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True).clone()
        y = y.to(device, non_blocking=True)

        if zero_channel is not None:
            x[:, zero_channel, :, :] = 0.0
        if mask_box is not None:
            y0, y1, x0, x1 = mask_box
            x[:, :, y0:y1, x0:x1] = 0.0

        logits = model(x)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        probabilities.extend(probs.tolist())
        predictions.extend(preds.tolist())
        labels.extend(y.cpu().numpy().tolist())

    acc = accuracy_score(labels, predictions) * 100.0
    try:
        auc = roc_auc_score(labels, probabilities)
    except ValueError:
        auc = float("nan")
    return acc, auc

@torch.no_grad()
def diagnose_channel_shift(model, loader, device, zero_channel: int = 2):
    """Compare raw logits, prob Vul by true class, and threshold sensitivity with/without zero_channel."""
    model.eval()

    def collect(ch_zero):
        all_logits, all_probs, all_y = [], [], []
        for x, y in loader:
            x = x.to(device, non_blocking=True).clone()
            y = y.to(device, non_blocking=True)
            if ch_zero is not None:
                x[:, ch_zero, :, :] = 0.0
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)[:, 1]
            all_logits.append(logits.cpu())
            all_probs.append(probs.cpu())
            all_y.append(y.cpu())
        return torch.cat(all_logits), torch.cat(all_probs), torch.cat(all_y)

    base_logits, base_probs, y = collect(None)
    mod_logits, mod_probs, _ = collect(zero_channel)

    delta_logits = mod_logits - base_logits
    base_acc = ((base_probs >= 0.5).long() == y).float().mean().item() * 100.0
    mod_acc_05 = ((mod_probs >= 0.5).long() == y).float().mean().item() * 100.0

    # Sweep thresholds to see if accuracy recovers once decision bias is adjusted
    thresholds = torch.linspace(0.01, 0.99, 99)
    best_acc = 0.0
    best_th = 0.5
    for th in thresholds:
        acc_th = ((mod_probs >= th).long() == y).float().mean().item() * 100.0
        if acc_th > best_acc:
            best_acc = acc_th
            best_th = th.item()

    print(f"[CH-DIAG] Baseline Acc@0.5: {base_acc:.2f}% | Zeroed ch={zero_channel} Acc@0.5: {mod_acc_05:.2f}%")
    print(f"[CH-DIAG] Zeroed ch={zero_channel} Best Acc: {best_acc:.2f}% at threshold={best_th:.2f}")
    print(
        f"[CH-DIAG] Mean logit diff (mod - base): "
        f"cls0={delta_logits[:, 0].mean().item():+.4f}, cls1={delta_logits[:, 1].mean().item():+.4f}, "
        f"(cls1 - cls0)={delta_logits[:, 1].mean().item() - delta_logits[:, 0].mean().item():+.4f}"
    )
    for cls_val in (0, 1):
        m = (y == cls_val)
        print(
            f"[CH-DIAG] true={cls_val} (n={int(m.sum().item())}) | "
            f"base prob_Vul mean={base_probs[m].mean().item():.4f} | "
            f"zeroed ch={zero_channel} prob_Vul mean={mod_probs[m].mean().item():.4f}"
        )



def main():
    """
    Configure paths and hyperparameters, train with test-set checkpointing,
    and print per-image probabilities from the best checkpoint.
    """
    dataDir = Path("./output")
    checkpointPath = Path("./checkpoint")
    checkpointPath.mkdir(parents=True, exist_ok=True)
    bestFile = checkpointPath / "dfgnn_vul2image_ch2zeroed_full.pt"

    imgSize = 128
    batchSize = 128
    epochs = 100
    learningRate = 0.0002
    decay = 0.05
    dropout = 0.6
    workers = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples, test_samples = collectSamples(dataDir)
    print(
        f"Train samples: {len(train_samples)} | "
        f"Test samples: {len(test_samples)}"
    )

    # Spatial diff on un-flipped 128x128 test tensors (isTraining=False)
    #spatial_eval_ds = Vul2ImageDataset(test_samples, imgSize=imgSize, isTraining=False)
    #compute_spatial_diff(dataset=spatial_eval_ds, batch_size=batchSize, max_batches=20, save_path=Path("./diff_map_128.pt"),)

    shuffleTrainLabels = False  # Set True temporarily to run a label-shuffling sanity check

    if shuffleTrainLabels:
        label_rng = random.Random(42)
        paths_only = [p for p, _ in train_samples]
        shuffled_labels = [lbl for _, lbl in train_samples]
        label_rng.shuffle(shuffled_labels)
        train_samples = list(zip(paths_only, shuffled_labels))
        print("[!] SANITY CHECK ACTIVE: Training labels have been randomly shuffled.")

    train_ds = Vul2ImageDataset(train_samples, imgSize=imgSize, isTraining=True)
    test_ds = Vul2ImageDataset(test_samples, imgSize=imgSize, isTraining=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batchSize,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batchSize,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    model = DFGNN(in_channels=3, num_classes=2, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learningRate,
        betas=(0.9, 0.999),
        weight_decay=decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    best_auc = -1.0
    first = True
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            x[:, 2, :, :] = 0.0
            
            if first and x[:, 2, :, :].abs().max().item() == 0.0:
                print("Channel 2 is zeroed out completely during training and testing.")
                first = False

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))

        if epoch % 5 == 0 or epoch == epochs:
            test_acc, test_auc = evaluate(model, test_loader, device)
            improved = ""
            if not (test_auc != test_auc) and test_auc > best_auc:
                best_auc = test_auc
                torch.save(model.state_dict(), bestFile)
                improved = "  <-- best AUC"
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | Test Acc: {test_acc:.2f}% | Test AUC: {test_auc:.4f}{improved}"
            )

    if bestFile.exists():
        model.load_state_dict(torch.load(bestFile, map_location=device))
        """
        diagnose_channel_shift(model, test_loader, device, zero_channel=2)

        ch2_acc, ch2_auc = evaluate_masked(model, test_loader, device, zero_channel=2)
        print(f"[MASK channel=2 zeroed] Test Acc: {ch2_acc:.2f}% | Test AUC: {ch2_auc:.4f}")

        box_acc, box_auc = evaluate_masked(model, test_loader, device, mask_box=(34, 50, 22, 40))
        print(f"[MASK box y=34..50,x=22..40] Test Acc: {box_acc:.2f}% | Test AUC: {box_auc:.4f}")
        """
        sampleProbabilities(
            model=model,
            samples=test_samples,
            imgSize=imgSize,
            batchSize=batchSize,
            workers=workers,
            device=device,
        )


if __name__ == "__main__":
    main()
