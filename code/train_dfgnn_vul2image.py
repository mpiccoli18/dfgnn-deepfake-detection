from pathlib import Path
import random
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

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


def collectSamples(
    dataDir: Path,
    seed: int = 42,
    trainRatio: float = 0.7,
    valRatio: float = 0.15,
):
    """
    Gather non-vulnerable (0) and vulnerable (1) .png plot paths, shuffle deterministically,
    and split into train, validation, and test sets.
    """
    if trainRatio <= 0 or valRatio < 0 or (trainRatio + valRatio) >= 1.0:
        raise ValueError("trainRatio and valRatio must be positive and sum to less than 1.0.")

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

    rng = random.Random(seed)
    rng.shuffle(allFiles)

    n = len(allFiles)
    train_end = int(n * trainRatio)
    val_end = train_end + int(n * valRatio)

    train_samples = allFiles[:train_end]
    val_samples = allFiles[train_end:val_end]
    test_samples = allFiles[val_end:]
    return train_samples, val_samples, test_samples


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

    print("\n[+] Per-image test probabilities (best validation checkpoint):")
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


def main():
    """
    Configure paths and hyperparameters, train with validation checkpointing,
    and evaluate once on the held-out test set.
    """
    dataDir = Path("./output")
    checkpointPath = Path("./checkpoint")
    checkpointPath.mkdir(parents=True, exist_ok=True)
    bestFile = checkpointPath / "dfgnn_vul2image.pt"

    imgSize = 128
    batchSize = 128
    epochs = 100
    learningRate = 0.0002
    decay = 0.05
    dropout = 0.6
    workers = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples, val_samples, test_samples = collectSamples(dataDir)
    print(
        f"Train samples: {len(train_samples)} | "
        f"Val samples: {len(val_samples)} | "
        f"Test samples: {len(test_samples)}"
    )

    shuffleTrainLabels = True  # Set True temporarily to run a label-shuffling sanity check

    if shuffleTrainLabels:
        label_rng = random.Random(42)
        paths_only = [p for p, _ in train_samples]
        shuffled_labels = [lbl for _, lbl in train_samples]
        label_rng.shuffle(shuffled_labels)
        train_samples = list(zip(paths_only, shuffled_labels))
        print("[!] SANITY CHECK ACTIVE: Training labels have been randomly shuffled.")
    
    train_ds = Vul2ImageDataset(train_samples, imgSize=imgSize, isTraining=True)
    val_ds = Vul2ImageDataset(val_samples, imgSize=imgSize, isTraining=False)
    test_ds = Vul2ImageDataset(test_samples, imgSize=imgSize, isTraining=False)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batchSize,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batchSize,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batchSize,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_mem,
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

    best_val_auc = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))

        if epoch % 5 == 0 or epoch == epochs:
            val_acc, val_auc = evaluate(model, val_loader, device)
            improved = ""
            if not (val_auc != val_auc) and val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(model.state_dict(), bestFile)
                improved = "  <-- best Val AUC"
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.2f}% | Val AUC: {val_auc:.4f}{improved}"
            )

    if bestFile.exists():
        model.load_state_dict(torch.load(bestFile, map_location=device))
        test_acc, test_auc = evaluate(model, test_loader, device)
        print(f"\n[+] Final Held-Out Test Performance (best Val AUC checkpoint): Acc={test_acc:.2f}% | AUC={test_auc:.4f}")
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
