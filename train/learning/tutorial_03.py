r"""
Tutorial 03 - U-Net (segmentation)
==================================

Tutorial 02 answered "WHAT is in this image?" (one label per image).
A U-Net answers "WHERE is it, pixel by pixel?" -> output is an image, not a label.

Task: given a 64x64 noisy image containing one bright shape, produce a
64x64 mask (1 = shape, 0 = background).

The U-Net idea in one sentence:
  Squeeze the image down to a compact summary (encoder / left side),
  then stretch it back up (decoder / right side),
  and on the way up, CONCATENATE the matching early features (skip connections)
  so the decoder can recover sharp edges instead of guessing.

Shape of the network (the "U"):
  encoder:  64 -> 32 -> 16          (each step: Conv,Conv,Pool)
  bottleneck: 16
  decoder:  16 -> 32 -> 64          (each step: Upsample, Concat skip, Conv,Conv)
  output:   64x64 with 1 channel (a mask)

Run it with:
    ..\venv\Scripts\python.exe tutorial_03.py
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)

# ----------------------------------------------------------------------
# 1. Fake segmentation dataset: image + matching mask
#    A bright disc/square at a random spot, background = noise.
# ----------------------------------------------------------------------
def make_sample():
    img = torch.rand(1, 64, 64) * 0.3            # noisy dark background
    mask = torch.zeros(1, 64, 64)

    cy, cx = torch.randint(16, 48, (2,)).tolist()  # center, kept away from borders
    r = 8
    rows = torch.arange(64).view(64, 1)           # row index per pixel
    cols = torch.arange(64).view(1, 64)           # col index per pixel
    disc = (rows - cy) ** 2 + (cols - cx) ** 2 <= r ** 2

    img[0][disc] = 1.0                            # bright shape in the image
    mask[0][disc] = 1.0                           # 1 where the shape is
    return img, mask

images, masks = zip(*[make_sample() for _ in range(400)])
x = torch.stack(images)                           # (400, 1, 64, 64)
y = torch.stack(masks)                            # (400, 1, 64, 64)

n_train = 320
train = DataLoader(TensorDataset(x[:n_train], y[:n_train]), batch_size=16, shuffle=True)
val = DataLoader(TensorDataset(x[n_train:], y[n_train:]), batch_size=16)

# ----------------------------------------------------------------------
# 2. Building blocks
# ----------------------------------------------------------------------
class DoubleConv(nn.Module):
    """Conv -> ReLU -> Conv -> ReLU. The standard U-Net block."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),   # padding=1 keeps H,W
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        # ---- encoder (left arm of the U): 1 -> 16 -> 32 -> 64
        self.enc1 = DoubleConv(1, 16)     # 64x64
        self.enc2 = DoubleConv(16, 32)    # 32x32
        self.enc3 = DoubleConv(32, 64)    # 16x16
        self.pool = nn.MaxPool2d(2)

        # ---- bottleneck
        self.bottleneck = DoubleConv(64, 128)   # 8x8, the "summary"

        # ---- decoder (right arm): up, concat skip, convolve
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")   # 8 -> 16
        self.dec2 = DoubleConv(128 + 64, 64)    # concat bottleneck+skip2
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")   # 16 -> 32
        self.dec1 = DoubleConv(64 + 32, 32)     # concat + skip1
        self.up0 = nn.Upsample(scale_factor=2, mode="nearest")   # 32 -> 64
        self.dec0 = DoubleConv(32 + 16, 16)     # concat + skip0

        # ---- 1x1 conv: 16 -> 1 channel of logits (the mask)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        s1 = self.enc1(x)          # save skip 1: (B,16,64,64)
        s2 = self.enc2(self.pool(s1))   # (B,32,32,32)
        s3 = self.enc3(self.pool(s2))   # (B,64,16,16)

        b = self.bottleneck(self.pool(s3))          # (B,128,8,8)

        d2 = self.dec2(torch.cat([self.up2(b), s3], dim=1))   # (B,64,16,16)
        d1 = self.dec1(torch.cat([self.up1(d2), s2], dim=1))  # (B,32,32,32)
        d0 = self.dec0(torch.cat([self.up0(d1), s1], dim=1))  # (B,16,64,64)

        return self.head(d0)       # (B,1,64,64) logits, no sigmoid yet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
print(f"Device: {device} | parameters: {sum(p.numel() for p in model.parameters()):,}")

# ----------------------------------------------------------------------
# 3. Loss + optimizer
#    BCEWithLogitsLoss = sigmoid + binary cross-entropy in one stable op.
#    That's why the model outputs logits and we never call sigmoid in forward.
# ----------------------------------------------------------------------
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def dice_score(logits, target, threshold=0.0):
    """Overlap between prediction and ground truth, 0..1 (1 = perfect)."""
    pred = (logits > threshold).float()
    inter = (pred * target).sum()
    return (2 * inter / (pred.sum() + target.sum() + 1e-8)).item()

# ----------------------------------------------------------------------
# 4. Training loop
# ----------------------------------------------------------------------
EPOCHS = 4
for epoch in range(EPOCHS):
    model.train()
    for xb, yb in train:
        logits = model(xb.to(device))
        loss = loss_fn(logits, yb.to(device))

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    # validation
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in val:
            logits = model(xb.to(device))
            total += dice_score(logits, yb.to(device))
            n += 1
    print(f"epoch {epoch + 1}/{EPOCHS} | val dice = {total / n:.3f}")

# ----------------------------------------------------------------------
# 5. Show one prediction as ASCII art (no matplotlib needed)
#    '#' = predicted shape, '.' = background
# ----------------------------------------------------------------------
model.eval()
with torch.no_grad():
    xb, yb = next(iter(val))
    logits = model(xb.to(device))
    pred = (logits[0, 0] > 0).cpu()

print(f"\nGround truth (top) vs prediction (bottom), dice = {dice_score(logits, yb.to(device)):.3f}\n")
for tag, grid in (("TRUE", yb[0, 0] > 0.5), ("PRED", pred)):
    print(tag)
    for row in grid[::2]:          # every 2nd row so it fits on screen
        print("".join("#" if v else "." for v in row[::1]))
    print()