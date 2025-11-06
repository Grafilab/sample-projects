# CIFAR-100 — ResNet50 Transfer Learning (PyTorch / AMP / Single GPU)

This repo contains a single training script:

`train_cifar100_resnet50.py`

It fine-tunes a pretrained **ResNet-50 (ImageNet weights)** on **CIFAR-100**.

---

## Requirements

The script assumes:

- python ≥ 3.10
- pytorch ≥ 2.1
- torchvision ≥ 0.16
- nvidia container runtime OR direct on-metal GPU
- CUDA-capable GPU (tested on 4090 / A100)

Install:

```bash
pip install torch torchvision tensorboard
```

---

## Running

```bash
python train_cifar100_resnet50.py \
  --data-root ./data \
  --epochs 60 \
  --batch-size 256 \
  --amp \
  --logdir runs/cifar100_resnet50 \
  --num-workers 0 \
  --pin-memory 0 \
  --persistent-workers 0
```

---

## TensorBoard

Inside the container:

```bash
tensorboard --logdir runs
```

If you need to tunnel:

```bash
ssh -L 6006:localhost:6006 <user>@<host> -p <port>
```

Then open:

http://localhost:6006

---

## Expected performance (4090 reference)

~40–60 minutes for 60 epochs (batch size 256, AMP enabled)

Top-1 accuracy usually ~80-82% once tuned.

---

## Notes

- CIFAR-100 is auto-downloaded into `--data-root`
- checkpoints are saved to `checkpoints/cifar100_resnet50`
- you can resume with `--resume path/to/best.pth`
- you can freeze backbone initially by setting `--freeze-backbone-epochs`