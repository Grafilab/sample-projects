#!/usr/bin/env python
"""
CIFAR-100 Transfer Learning with ResNet50 (ImageNet-pretrained)
- Single-GPU (CUDA) training with automatic mixed precision (AMP)
- Strong augmentations (RandAugment, RandomErasing)
- Cosine scheduler with warmup, AdamW optimizer
- Optional backbone freezing and gradual unfreezing
- Checkpointing (best + last), resume support
- TensorBoard logging (scalars, learning rate, accuracy)
- TQDM progress bars for per-batch visibility

Run:
  python train_cifar100_resnet50.py --data-root ./data --epochs 60 --batch-size 256 --amp --logdir runs/cifar100_resnet50

Install:
  pip install torch torchvision tensorboard tqdm

Launch TensorBoard:
  tensorboard --logdir runs
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import torchvision
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
import multiprocessing as mp
from tqdm.auto import tqdm

# Use standard ImageNet normalization constants to avoid version-specific .meta lookups
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 1337) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic for teaching/repro (slight perf cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class Config:
    data_root: str
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    warmup_epochs: int
    freeze_backbone_epochs: int
    num_workers: int
    amp: bool
    logdir: str | None
    resume: str | None
    save_dir: str
    label_smoothing: float
    dropout: float
    grad_clip_norm: float
    mixup_alpha: float
    cutmix_alpha: float
    seed: int
    pin_memory: bool
    persistent_workers: bool
    mp_start_method: str | None


class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing: float = 0.0):
        super().__init__()
        assert 0.0 <= smoothing < 1.0
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))


def build_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandAugment(num_ops=2, magnitude=10),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.25),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, test_tf


def build_dataloaders(cfg: Config, img_size: int = 224):
    train_tf, test_tf = build_transforms(img_size)
    train_set = torchvision.datasets.CIFAR100(root=cfg.data_root, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR100(root=cfg.data_root, train=False, download=True, transform=test_tf)

    # Avoid shared-memory issues in constrained containers: allow --num-workers 0 and disable pin_memory
    loader_kwargs = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers if cfg.num_workers > 0 else False,
    )

    train_loader = DataLoader(
        train_set, shuffle=True, drop_last=True, **loader_kwargs
    )
    test_loader = DataLoader(
        test_set, shuffle=False, **loader_kwargs
    )
    return train_loader, test_loader


def replace_head(model: nn.Module, num_classes: int, dropout: float = 0.0) -> nn.Module:
    in_features = model.fc.in_features
    head = [nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(), nn.Linear(in_features, num_classes)]
    model.fc = nn.Sequential(*head)
    return model


def build_model(num_classes: int = 100, dropout: float = 0.0) -> nn.Module:
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model = replace_head(model, num_classes=num_classes, dropout=dropout)
    return model


def param_groups_lrd(model: nn.Module, base_lr: float, weight_decay: float):
    # Decoupled weight decay; exclude norm/bias
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith('bias') or 'bn' in name or 'norm' in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "lr": base_lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": base_lr, "weight_decay": 0.0},
    ]


def cosine_with_warmup(it, max_it, base_lr, warmup_it):
    if it < warmup_it:
        return base_lr * float(it) / float(max(1, warmup_it))
    progress = (it - warmup_it) / float(max(1, max_it - warmup_it))
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


def mixup_cutmix(inputs, targets, mixup_alpha=0.0, cutmix_alpha=0.0):
    if mixup_alpha <= 0 and cutmix_alpha <= 0:
        return inputs, targets, 1.0, None

    lam = 1.0
    bs = inputs.size(0)
    index = torch.randperm(bs, device=inputs.device)

    if cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < 0.5):
        lam = torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample().item()
        H, W = inputs.size(2), inputs.size(3)
        r_x = random.randint(0, W)
        r_y = random.randint(0, H)
        r_w = int(W * math.sqrt(1 - lam))
        r_h = int(H * math.sqrt(1 - lam))
        x1 = max(r_x - r_w // 2, 0)
        y1 = max(r_y - r_h // 2, 0)
        x2 = min(r_x + r_w // 2, W)
        y2 = min(r_y + r_h // 2, H)
        inputs[:, :, y1:y2, x1:x2] = inputs[index, :, y1:y2, x1:x2]
        lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    else:
        lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
        inputs = lam * inputs + (1 - lam) * inputs[index, :]

    targets_a, targets_b = targets, targets[index]
    return inputs, (targets_a, targets_b), lam, index


def loss_with_targets(loss_fn, logits, targets, lam, index):
    if isinstance(targets, tuple):
        ta, tb = targets
        return lam * loss_fn(logits, ta) + (1 - lam) * loss_fn(logits, tb)
    else:
        return loss_fn(logits, targets)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append((correct_k * (100.0 / batch_size)).item())
        return res


def save_checkpoint(state: dict, is_best: bool, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(state, os.path.join(save_dir, 'last.pth'))
    if is_best:
        torch.save(state, os.path.join(save_dir, 'best.pth'))


def train_one_epoch(model, loader, optimizer, scaler, device, epoch, cfg: Config,
                    loss_fn, writer: SummaryWriter | None, total_iters, start_iter):
    model.train()
    epoch_loss = 0.0
    top1_meter, top5_meter = 0.0, 0.0
    iters = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch+1}", leave=False)

    for i, (images, targets) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        images, mix_targets, lam, index = mixup_cutmix(images, targets, cfg.mixup_alpha, cfg.cutmix_alpha)

        lr = cosine_with_warmup(start_iter + i, total_iters, cfg.lr, cfg.warmup_epochs * len(loader))
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        optimizer.zero_grad(set_to_none=True)

        if cfg.amp:
            with torch.amp.autocast('cuda'):
                logits = model(images)
                loss = loss_with_targets(loss_fn, logits, mix_targets, lam, index)
            scaler.scale(loss).backward()
            if cfg.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = loss_with_targets(loss_fn, logits, mix_targets, lam, index)
            loss.backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()

        # Metrics (use unmixed targets for accuracy)
        with torch.no_grad():
            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
        epoch_loss += loss.item()
        top1_meter += acc1
        top5_meter += acc5
        iters += 1

        if writer is not None:
            global_step = start_iter + i
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/lr', lr, global_step)
            writer.add_scalar('train/top1', acc1, global_step)
            writer.add_scalar('train/top5', acc5, global_step)

        pbar.set_postfix({
            'loss': f"{loss.item():.3f}",
            'acc1': f"{acc1:.1f}",
            'lr': f"{lr:.2e}",
        })

    return epoch_loss / iters, top1_meter / iters, top5_meter / iters


def evaluate(model, loader, device):
    model.eval()
    loss_meter = 0.0
    top1_meter, top5_meter = 0.0, 0.0
    iters = 0
    loss_fn_eval = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            loss = loss_fn_eval(logits, targets)
            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
            loss_meter += loss.item()
            top1_meter += acc1
            top5_meter += acc5
            iters += 1

    return loss_meter / iters, top1_meter / iters, top5_meter / iters


def maybe_freeze_backbone(model: nn.Module, freeze: bool):
    for name, p in model.named_parameters():
        if not name.startswith('fc'):
            p.requires_grad = not freeze


def parse_args() -> Config:
    p = argparse.ArgumentParser(description='CIFAR-100 Transfer Learning with ResNet50 (GPU, AMP)')
    p.add_argument('--data-root', type=str, default='./data')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--freeze-backbone-epochs', type=int, default=0,
                   help='Freeze backbone for first N epochs, then unfreeze for full fine-tune.')
    p.add_argument('--num-workers', type=int, default=0,
                   help='Set to 0 on small Docker containers to avoid shared memory (shm) crashes.')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--logdir', type=str, default='runs/cifar100_resnet50')
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--save-dir', type=str, default='checkpoints/cifar100_resnet50')
    p.add_argument('--label-smoothing', type=float, default=0.1)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--grad-clip-norm', type=float, default=1.0)
    p.add_argument('--mixup-alpha', type=float, default=0.0)
    p.add_argument('--cutmix-alpha', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--pin-memory', type=int, default=0, choices=[0, 1],
                   help='Enable only if your environment has adequate host-pinned memory and shm.')
    p.add_argument('--persistent-workers', type=int, default=0, choices=[0, 1])
    p.add_argument('--mp-start-method', type=str, default=None, choices=['spawn', 'fork', 'forkserver', None],
                   help='Override torch multiprocessing start method. spawn is safest in many containers.')

    args = p.parse_args()

    return Config(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        num_workers=args.num_workers,
        amp=args.amp,
        logdir=args.logdir,
        resume=args.resume,
        save_dir=args.save_dir,
        label_smoothing=args.label_smoothing,
        dropout=args.dropout,
        grad_clip_norm=args.grad_clip_norm,
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        seed=args.seed,
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        mp_start_method=args.mp_start_method,
    )


def main():
    cfg = parse_args()
    set_seed(cfg.seed)

    # Optional: adjust multiprocessing start method to avoid worker crashes in some containers
    if cfg.mp_start_method is not None:
        try:
            mp.set_start_method(cfg.mp_start_method, force=True)
        except RuntimeError:
            pass

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        print('[WARN] CUDA not available. This script is intended for GPU servers; will run on CPU but slowly.')

    writer = SummaryWriter(log_dir=cfg.logdir) if cfg.logdir else None

    print(f"Using device: {device}")
    start_time = time.time()

    # Data
    train_loader, test_loader = build_dataloaders(cfg, img_size=224)

    # If shared-memory errors occur, suggest safer runtime flags
    if cfg.num_workers > 0 and cfg.pin_memory and cfg.persistent_workers:
        print('[HINT] If you see dataloader bus errors, try: --num-workers 0 --pin-memory 0 --persistent-workers 0')

    # Model
    model = build_model(num_classes=100, dropout=cfg.dropout)
    maybe_freeze_backbone(model, freeze=(cfg.freeze_backbone_epochs > 0))
    model.to(device)

    # Optimizer / Loss
    optim = torch.optim.AdamW(param_groups_lrd(model, cfg.lr, cfg.weight_decay))
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)
    loss_fn = LabelSmoothingCE(cfg.label_smoothing)

    best_top1 = 0.0
    start_epoch = 0

    # Resume
    if cfg.resume is not None and os.path.isfile(cfg.resume):
        print(f"Resuming from: {cfg.resume}")
        ckpt = torch.load(cfg.resume, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        optim.load_state_dict(ckpt['optim'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_top1 = ckpt.get('best_top1', 0.0)

    total_iters = len(train_loader) * cfg.epochs

    for epoch in range(start_epoch, cfg.epochs):
        if cfg.freeze_backbone_epochs > 0 and epoch == cfg.freeze_backbone_epochs:
            print('Unfreezing backbone for full fine-tuning...')
            maybe_freeze_backbone(model, freeze=False)

        train_loss, train_top1, train_top5 = train_one_epoch(
            model, train_loader, optim, scaler, device, epoch, cfg, loss_fn,
            writer, total_iters, start_iter=epoch * len(train_loader)
        )

        val_loss, val_top1, val_top5 = evaluate(model, test_loader, device)

        if writer is not None:
            writer.add_scalar('val/loss', val_loss, epoch)
            writer.add_scalar('val/top1', val_top1, epoch)
            writer.add_scalar('val/top5', val_top5, epoch)

        is_best = val_top1 > best_top1
        best_top1 = max(best_top1, val_top1)

        save_checkpoint({
            'epoch': epoch,
            'model': model.state_dict(),
            'optim': optim.state_dict(),
            'scaler': scaler.state_dict(),
            'best_top1': best_top1,
            'cfg': vars(cfg),
        }, is_best=is_best, save_dir=cfg.save_dir)

        print(
            f"Epoch {epoch+1}/{cfg.epochs}: "
            f"train_loss={train_loss:.4f} top1={train_top1:.2f} top5={train_top5:.2f} | "
            f"val_loss={val_loss:.4f} top1={val_top1:.2f} top5={val_top5:.2f} | "
            f"best_top1={best_top1:.2f}"
        )

    total_time = time.time() - start_time
    print(f"Done. Total training time: {total_time/60:.1f} min (device={device}, amp={cfg.amp})")

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    main()
