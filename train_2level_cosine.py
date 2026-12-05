import torch.nn.functional as F
from pathlib import Path
import random
from model import UNet3D
from validation import validate, predict_volume, dice_per_region
import torch
from dataset import TumorPatchDataset
from torch.utils.data import DataLoader
import argparse
import csv
import json
from time import perf_counter
from torch.utils.tensorboard import SummaryWriter

def save_checkpoint(state, path):
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def write_metrics(history, path):
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary_path.replace(path)

device="cuda"

def bce_dice_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)

    probs = logits.sigmoid()
    dims = (2, 3, 4)
    intersection = (probs * targets).sum(dim=dims)
    total = probs.sum(dim=dims) + targets.sum(dim=dims)
    soft_dice = (2 * intersection + 1e-6) / (total + 1e-6)

    return bce + (1 - soft_dice.mean())

def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    num_samples = 0

    for batch_idx, (scans, targets) in enumerate(loader, start=1):
        scans = scans.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(scans)
        loss = bce_dice_loss(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = scans.size(0)
        total_loss += loss.item() * batch_size
        num_samples += batch_size

        if batch_idx == 1 or batch_idx % 20 == 0:
            print(f"Batch {batch_idx:03d} | BCE + Dice {loss.item():.4f}")

    print(f"Epoch mean BCE + Dice: {total_loss / num_samples:.4f}")
    return total_loss / num_samples

data_root = Path("data/raw/Task01_BrainTumour")

def load_pairs():
    images = {p.name: p for p in (data_root / "imagesTr").glob("BRATS_*.nii.gz")}
    labels = {p.name: p for p in (data_root / "labelsTr").glob("BRATS_*.nii.gz")}

    missing_labels = sorted(images.keys() - labels.keys())
    missing_images = sorted(labels.keys() - images.keys())
    
    if len(missing_images) != 0 or len(missing_labels) != 0:
        raise ValueError("Missing labels or images")
    
    return images, labels

def create_case_pairs(images, labels):
    case_ids = sorted(images)
    # random.Random(42).shuffle(case_ids)

    n_train = int(0.8 * len(case_ids))
    n_val = int(0.1 * len(case_ids))

    train_ids = case_ids[:n_train]
    val_ids = case_ids[n_train:n_train + n_val]
    test_ids = case_ids[n_train + n_val:]

    train_pairs = [(images[name], labels[name]) for name in train_ids]
    val_pairs = [(images[name], labels[name]) for name in val_ids]
    test_pairs = [(images[name], labels[name]) for name in test_ids]

    return train_pairs, val_pairs, test_pairs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10, help="Final epoch number")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path("runs/unet3d_2level_cosine")
    source_checkpoint = Path("runs/unet3d_finetune_lr3e4/best.pt")
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    metrics_path = run_dir / "metrics.csv"

    images, labels = load_pairs()
    train_pairs, val_pairs, test_pairs = create_case_pairs(images, labels)

    config = {
        "patch_size": 64,
        "validation_stride": 32,
        "batch_size": 2,
        "num_workers": 0,
        "loss": "BCE + soft Dice",
        "optimizer": "AdamW",
        "learning_rate": 3e-4,
        "min_learning_rate": 1e-5,
        "cosine_epochs": 20,
        "source_checkpoint": str(source_checkpoint),
        "selection_metric": "mean validation Dice",
        "splits": {
            split: [Path(image_path).name for image_path, _ in pairs]
            for split, pairs in (
                ("train", train_pairs),
                ("validation", val_pairs),
                ("test", test_pairs),
            )
        },
    }

    config_path = run_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("The configuration or case split has changed.")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    resume_path = last_path if last_path.exists() else source_checkpoint
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)

    model = UNet3D().to(device)
    model.load_state_dict(checkpoint["model_state"])

    resuming = last_path.exists()

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    if not resuming:
        for group in optimizer.param_groups:
            group["lr"] = config["learning_rate"]
            group["initial_lr"] = config["learning_rate"]

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["cosine_epochs"],
        eta_min=config["min_learning_rate"],
    )

    if resuming:
        scheduler.load_state_dict(checkpoint["scheduler_state"])

    for group in optimizer.param_groups:
        group["lr"] = config["learning_rate"]

    train_dataset = TumorPatchDataset(train_pairs, patch_size=config["patch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
    )

    best_dice = checkpoint.get("best_val_dice", checkpoint["mean_val_dice"])
    history = checkpoint.get("history", [])

    if last_path.exists():
        best_dice = checkpoint["best_val_dice"]
        history = checkpoint["history"]

        if checkpoint["mean_val_dice"] == best_dice:
            save_checkpoint(checkpoint, best_path)
    else:
        best_dice = checkpoint["mean_val_dice"]
        history = []
        save_checkpoint(checkpoint, best_path)

    if history:
        write_metrics(history, metrics_path)

    start_epoch = checkpoint["epoch"] + 1
    print(f"Loaded {resume_path} | next epoch {start_epoch} | best Dice {best_dice:.6f}")

    with SummaryWriter(
        log_dir=str(run_dir / "tensorboard"),
        purge_step=start_epoch,
    ) as writer:
        for epoch in range(start_epoch, args.epochs + 1):
            start_time = perf_counter()
            epoch_lr = optimizer.param_groups[0]["lr"]
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            scheduler.step()
            region_means, _ = validate(model, val_pairs, train_dataset._load_case)

            whole, core, enhancing = region_means.tolist()
            mean_dice = region_means.mean().item()
            improved = mean_dice > best_dice
            if improved:
                best_dice = mean_dice

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_dice_whole": whole,
                "val_dice_core": core,
                "val_dice_enhancing": enhancing,
                "mean_val_dice": mean_dice,
                "epoch_seconds": round(perf_counter() - start_time, 2),
            })

            state = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_dice": [whole, core, enhancing],
                "mean_val_dice": mean_dice,
                "best_val_dice": best_dice,
                "history": history,
            }
            save_checkpoint(state, last_path)
            if improved:
                save_checkpoint(state, best_path)
            write_metrics(history, metrics_path)
            
            writer.add_scalar("train/bce_dice_loss", train_loss, epoch)
            writer.add_scalar("val/dice_whole", whole, epoch)
            writer.add_scalar("val/dice_core", core, epoch)
            writer.add_scalar("val/dice_enhancing", enhancing, epoch)
            writer.add_scalar("val/mean_dice", mean_dice, epoch)
            writer.add_scalar("time/epoch_seconds", history[-1]["epoch_seconds"], epoch)
            writer.add_scalar("train/learning_rate", epoch_lr, epoch)
            writer.flush()

            print(
                f"Epoch {epoch:02d} | loss {train_loss:.4f} | "
                f"whole {whole:.4f} | core {core:.4f} | enhancing {enhancing:.4f} | "
                f"mean Dice {mean_dice:.4f}{' | saved best' if improved else ''}"
            )


if __name__ == "__main__":
    main()