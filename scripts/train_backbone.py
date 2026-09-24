"""Fine-tune an ImageNet ResNet-50 on one benchmark's in-distribution domain.

WILDS served its pretrained checkpoints from CodaLab, which has been down since
April 2026, so a benchmark added after that has to be trained here. The recipe is
plain ERM on purpose. This study measures what a detector sees downstream of a
model, and the error stream the detector literature describes is an ordinary
model's; a robust-training method would change the thing being measured.


Checkpoints go to models/<key>_resnet50.pt, the epoch log to results/.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from benchmarks import TerraSplit, eval_transform, train_transform
from paths import MODELS, RESULTS

SEED = 0
WORKERS = 10
BATCH = 48

# The usual ERM recipe for this benchmark.
CONFIG = {
    "terra": {"classes": 10, "epochs": 30, "lr": 3e-3, "weight_decay": 1e-4},
}


def build_splits(key):
    """(fit set, selection set) for one benchmark.

    Selection never touches the split the stream experiments read: Terra
    Incognita uses its published validation split and leaves test alone.
    """
    if key == "terra":
        return (TerraSplit("train", train_transform()),
                TerraSplit("id_val", eval_transform()))
    raise ValueError(key)


def loader(dataset, shuffle):
    return DataLoader(dataset, batch_size=BATCH, shuffle=shuffle, num_workers=WORKERS,
                      pin_memory=True, drop_last=shuffle, persistent_workers=True)


def accuracy(model, data, device):
    model.eval()
    right = total = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for images, labels, _ in data:
            images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            pred = model(images).argmax(1).cpu()
            right += int((pred == labels).sum())
            total += len(labels)
    return right / total


def main(key):
    config = CONFIG[key]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    fit, selection = build_splits(key)
    fit_loader, selection_loader = loader(fit, True), loader(selection, False)

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, config["classes"])
    model = model.to(device, memory_format=torch.channels_last)

    optimiser = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9,
                                weight_decay=config["weight_decay"], nesterov=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, config["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    log = RESULTS / f"train_{key}.txt"
    lines = [f"resnet50 on {key}: {len(fit)} fit, {len(selection)} selection, "
             f"{config['epochs']} epochs, lr {config['lr']}, batch {BATCH}"]
    print(lines[0], flush=True)

    best = -1.0
    for epoch in range(config["epochs"]):
        model.train()
        started, running, seen = time.time(), 0.0, 0
        for images, labels, _ in fit_loader:
            images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            running += float(loss.detach()) * len(labels)
            seen += len(labels)
        schedule.step()
        score = accuracy(model, selection_loader, device)
        line = (f"epoch {epoch + 1:3d}  loss {running / seen:.4f}  "
                f"selection acc {score:.4f}  {time.time() - started:.0f}s")
        print(line, flush=True)
        lines.append(line)
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "classes": config["classes"],
                        "epoch": epoch + 1, "selection_accuracy": score},
                       MODELS / f"{key}_resnet50.pt")
    lines.append(f"kept the checkpoint at selection accuracy {best:.4f}")
    log.write_text("\n".join(lines) + "\n")
    print(lines[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=sorted(CONFIG))
    main(parser.parse_args().key)
