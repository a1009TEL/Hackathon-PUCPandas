r"""
Tutorial 02 - Your first CNN (Convolutional Neural Network)
===========================================================

Last time a network looked at 1 number (x) and predicted 1 number (y).
Now it looks at an IMAGE: a grid of 28x28 = 784 pixels.

Task: classify which way a bright line is tilted -> 4 classes (0, 45, 90, 135 deg).

Why a CNN instead of a plain Linear layer?
  A plain layer would need 784 * N weights and would have no idea that
  "pixels near each other" belong together. A CNN slides small filters
  over the image, so it learns shapes (edges/lines) with far fewer weights.

New building blocks (that's all a CNN is):
  Conv2d    -> slides a small filter over the image, makes a feature map
  ReLU      -> keeps positive values, zeroes negatives (non-linearity)
  MaxPool2d -> shrinks the map, keeps the strongest response
  Flatten   -> turns the 2D map into a 1D vector for the classifier

Run it with:
    ..\venv\Scripts\python.exe tutorial_02.py
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)

# ----------------------------------------------------------------------
# 1. Fake image dataset (no download, no files)
#    2000 images of 28x28, each with a bright line at one of 4 angles.
# ----------------------------------------------------------------------
def make_image(angle_deg: int) -> torch.Tensor:
    img = torch.zeros(1, 28, 28)                 # 1 channel = grayscale
    rad = angle_deg * 3.14159 / 180
    for t in range(-12, 13):                     # draw the line pixel by pixel
        row = int(14 + t * torch.sin(torch.tensor(rad)).item())
        col = int(14 + t * torch.cos(torch.tensor(rad)).item())
        if 0 <= row < 28 and 0 <= col < 28:
            img[0, row, col] = 1.0
    return img

ANGLES = [0, 45, 90, 135]
images, labels = [], []
for _ in range(500):                             # 500 per class
    for label, angle in enumerate(ANGLES):
        images.append(make_image(angle))
        labels.append(label)

x = torch.stack(images)                          # (2000, 1, 28, 28)
y = torch.tensor(labels)                         # (2000,)

# 80% train / 20% test
n_train = 1600
train = DataLoader(TensorDataset(x[:n_train], y[:n_train]), batch_size=64, shuffle=True)
test = DataLoader(TensorDataset(x[n_train:], y[n_train:]), batch_size=64)

# ----------------------------------------------------------------------
# 2. The CNN
#    (1,28,28) -> Conv -> (8,26,26) -> Pool -> (8,13,13)
#              -> Conv -> (16,11,11) -> Pool -> (16,5,5)
#              -> Flatten -> (400,) -> Linear -> (4,) = 4 class scores
# ----------------------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3),       # 1 -> 8 feature maps
            nn.ReLU(),
            nn.MaxPool2d(2),                      # halve width & height
            nn.Conv2d(8, 16, kernel_size=3),      # 8 -> 16 feature maps
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                         # 16*5*5 = 400
            nn.Linear(16 * 5 * 5, 4),             # 400 -> 4 class scores
        )

    def forward(self, x):
        return self.classifier(self.features(x))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN().to(device)
print(f"Device: {device} | parameters: {sum(p.numel() for p in model.parameters())}")

loss_fn = nn.CrossEntropyLoss()                  # the standard loss for classes
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ----------------------------------------------------------------------
# 3. Training loop: now we loop over BATCHES, not one big tensor
# ----------------------------------------------------------------------
EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    for xb, yb in train:
        xb, yb = xb.to(device), yb.to(device)    # move batch to GPU/CPU

        logits = model(xb)                       # forward: raw scores per class
        loss = loss_fn(logits, yb)               # compare with true labels

        loss.backward()                          # gradients
        optimizer.step()                         # update weights
        optimizer.zero_grad()                    # reset gradients

    # Evaluate on data the model never trained on
    model.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in test:
            preds = model(xb.to(device)).argmax(dim=1)
            correct += (preds == yb.to(device)).sum().item()
    acc = correct / len(test.dataset)
    print(f"epoch {epoch + 1}/{EPOCHS} | test accuracy = {acc:.1%}")

# ----------------------------------------------------------------------
# 4. Predict a single unseen image (a 45-degree line -> class 1)
# ----------------------------------------------------------------------
model.eval()
with torch.no_grad():
    sample = make_image(45).unsqueeze(0).to(device)
    probs = model(sample).softmax(dim=1)
print(f"\nPrediction for a 45° line: class {probs.argmax().item()} "
      f"({probs.max().item():.0%} sure) | probabilities: "
      f"{[round(p, 3) for p in probs[0].tolist()]}")