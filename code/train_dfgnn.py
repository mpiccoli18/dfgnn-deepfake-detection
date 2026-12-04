import argparse
import argparse
from pathlib import Path
import random
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from dfgnn import DFGNN

class FaceCropDataset(Dataset):
    """Lazily loads and transforms face crop images from disk (0 = real, 1 = fake)."""

    def __init__(self, samples, imgSize: int = 128, isTraining: bool = True):
        """Build the image transform pipeline for training or evaluation."""
        self.samples = samples          # list of (path_str, label_int)
        aug = []
        if isTraining:
            aug.append(transforms.RandomHorizontalFlip(p=0.5))
        aug.extend([
            transforms.Resize((imgSize, imgSize)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.transform = transforms.Compose(aug)
    
    def __len__(self):
        """Return total number of samples in the split."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Read one image lazily from disk and return `(tensor, label)`."""
        path, label = self.samples[idx]
        with Image.open(path) as img:
            x = self.transform(img.convert("RGB"))
        return x, torch.tensor(label, dtype=torch.long)

def collectSamples(dataDir: Path, seed: int = 42, trainRatio: float = 0.8):
    """
    Gather real and fake image paths, shuffle deterministically, and split train/test.
    """
    
    real = [(str(p), 0) for p in sorted((dataDir / "real").glob("*.jpg"))]
    fake = [(str(p), 1) for p in sorted((dataDir / "fake").glob("*.jpg"))]
    allFiles = real + fake

    rng = random.Random(seed)
    rng.shuffle(allFiles)

    split_idx = int(len(allFiles) * trainRatio)
    return allFiles[:split_idx], allFiles[split_idx:]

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
    Print per-image real/fake probabilities to stdout
    """
    
    model.eval()
    ds = FaceCropDataset(samples, imgSize=imgSize, isTraining=False)
    loader = DataLoader(
        ds,
        batch_size=batchSize,
        shuffle=False,  # Keep order aligned with `samples`
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    print("\n[+] Per-image test probabilities (best checkpoint):")
    print("imagePath | true | predicted | prob Real | prob Fake")

    offset = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).cpu()
        preds = torch.argmax(logits, dim=-1).cpu()

        for i in range(x.size(0)):
            imgPath, trueLabel = samples[offset + i]
            predLabel = int(preds[i].item())
            probReal = float(probs[i, 0].item())
            probFake = float(probs[i, 1].item())
            print(f"{imgPath} | {trueLabel} | {predLabel} | {probReal:.6f} | {probFake:.6f}")

        offset += x.size(0)

def main():
    """
    Configure hardcoded paths and hyperparameters, then train and evaluate DFGNN.
    """
    dataDir = Path("./output")
    checkpointPath = Path("./checkpoint")
    imgSize = 128
    batchSize = 128
    epochs = 100
    learningRate = 0.0002
    decay = 0.05
    dropout = 0.6
    workers = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples, test_samples = collectSamples(dataDir)
    print(f"Train samples: {len(train_samples)} | Test samples: {len(test_samples)}")

    # Create lazy datasets and DataLoaders to keep host RAM usage low
    train_ds = FaceCropDataset(train_samples, imgSize=imgSize, isTraining=True)
    test_ds = FaceCropDataset(test_samples, imgSize=imgSize, isTraining=False)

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

    # Initialize DFGNN, loss function, AdamW optimizer, and step LR scheduler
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
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        # Standard forward -> loss -> backward -> optimizer step over training batches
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

        # Periodically evaluate on the held-out split and checkpoint the best AUC
        if epoch % 5 == 0 or epoch == epochs:
            acc, auc = evaluate(model, test_loader, device)
            improved = ""
            if not (auc != auc) and auc > best_auc:
                best_auc = auc
                torch.save(model.state_dict(), checkpointPath / "dfgnn_ffpp_c40_best.pt")
                improved = "  <-- best AUC"
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | Test Acc: {acc:.2f}% | Test AUC: {auc:.4f}{improved}"
            )
    
    if checkpointPath.exists():
        model.load_state_dict(torch.load(checkpointPath / "dfgnn_ffpp_c40_best.pt", map_location=device))
        sampleProbabilities(model=model, samples=test_samples, imgSize=imgSize, batchSize=batchSize, workers=workers, device=device)


if __name__ == "__main__":
    main()
