"""
improved_digit_cnn.py  (CPSC 254 - Assignment 5, Part 1a)

Improved MNIST CNN. Changes relative to the baseline digit_cnn.py:

  Architecture
    baseline : conv(1->10, 5x5) -> relu -> maxpool -> fc(1440->128) -> fc(128->10)
    improved : three conv blocks, each conv(3x3, padding=1) -> BatchNorm -> ReLU -> maxpool
                 block1  1 -> 32  channels   28x28 -> 14x14
                 block2 32 -> 64  channels   14x14 ->  7x7
                 block3 64 -> 128 channels    7x7  ->  3x3
               fc(128*3*3 -> 128) -> ReLU -> Dropout(0.3) -> fc(128 -> 10)

  Training
    baseline : SGD(lr=0.01, momentum=0.9), Normalize(0.5, 0.5), no augmentation
    improved : Adam(lr=1e-3, weight_decay=1e-4) + cosine learning-rate decay,
               MNIST mean/std normalization (0.1307, 0.3081),
               light data augmentation (random rotation/shift/scale) on the training set only,
               the best-scoring epoch is kept and saved.

Usage:
    python improved_digit_cnn.py                     # 15 epochs, saves improved_digit_cnn.pth
    python improved_digit_cnn.py --epochs 5 --no-augment --save ablation.pth
"""

import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


class CNN(nn.Module):
    """
    CNN for MNIST-like (1x28x28) input.
      - conv1 -> bn -> relu -> pool
      - conv2 -> bn -> relu -> pool
      - conv3 -> bn -> relu -> pool
      - fc1 -> relu -> dropout -> fc2
      - log_softmax output
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): input tensor shape (B,1,28,28)
        Returns:
            torch.Tensor: log-probabilities shape (B,10)
        """
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # (B, 32, 14, 14)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # (B, 64, 7, 7)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # (B, 128, 3, 3)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def set_seed(seed=42):
    """Set RNG seeds for python, numpy and torch to improve reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def get_device():
    """CUDA GPU (e.g. Colab) -> Apple Silicon GPU (MPS) -> CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Train `model` for a single epoch over `loader`.

    Returns:
        float: epoch average loss (per sample)
    """
    model.train()
    running_loss = 0.0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
    return running_loss / max(1, len(loader.dataset))


def evaluate(model, loader, device):
    """
    Evaluate model accuracy (fraction correct) on given loader.

    Returns:
        float: accuracy in [0.0, 1.0]
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return float(correct / total) if total > 0 else 0.0


def build_transforms(augment=True):
    normalize = transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])
    if not augment:
        return test_tf, test_tf
    # Small geometric jitter: makes the model less sensitive to how a digit is
    # positioned/tilted/sized, which also helps on real photos of handwriting (Part 1b).
    train_tf = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, test_tf


def main(args):
    """Train the improved CNN on MNIST and save the best weights to args.save."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.force_cpu:
        device = get_device()
    print("Using device:", device)

    set_seed(args.seed)

    train_tf, test_tf = build_transforms(augment=not args.no_augment)
    print(f"Data augmentation: {'off' if args.no_augment else 'on'}")

    num_workers = 0
    train_ds = datasets.MNIST(root='.', train=True, download=True, transform=train_tf)
    test_ds = datasets.MNIST(root='.', train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=False)

    model = CNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"Trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc, best_epoch = 0.0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        acc = evaluate(model, test_loader, device)
        scheduler.step()
        print(f"Epoch {epoch:02d}  Train loss: {loss:.4f}  Test Acc: {acc*100:.4f}%  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  ({time.time()-t0:.0f}s)")
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            # save CPU tensors so the file loads anywhere (CPU / CUDA / MPS)
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(state, args.save)

    print(f"Best Test Accuracy during run: {best_acc*100:.4f}% (epoch {best_epoch}) -> saved to {args.save}")
    print(f"Total training time: {time.time()-t0:.1f}s")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Improved MNIST CNN training script")
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-augment', action='store_true', help='disable training-set augmentation (ablation)')
    parser.add_argument('--save', type=str, default='improved_digit_cnn.pth')
    parser.add_argument('--force-cpu', action='store_true')
    args = parser.parse_args()
    main(args)
