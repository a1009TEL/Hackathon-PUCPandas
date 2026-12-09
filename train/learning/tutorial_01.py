r"""
Tutorial 01 - Your first neural network with PyTorch
====================================================

Goal: teach a network to learn a dead-simple rule:

    y = 2 * x + 1

We will NOT use a dataset file. We generate the data ourselves.
The whole script is ~40 lines. Read it top to bottom.

Run it with:
    ..\venv\Scripts\python.exe tutorial_01.py
"""

import torch

# ----------------------------------------------------------------------
# 1. Reproducibility: same random numbers every run (nice while learning)
# ----------------------------------------------------------------------
torch.manual_seed(0)

# ----------------------------------------------------------------------
# 2. Fake data: 100 points where y = 2x + 1, plus a tiny bit of noise
#    x shape: (100, 1)  -> 100 rows, 1 feature
#    y shape: (100, 1)  -> 100 rows, 1 target
# ----------------------------------------------------------------------
x = torch.rand(100, 1) * 10          # 100 random numbers between 0 and 10
y = 2 * x + 1 + 0.1 * torch.randn(100, 1)   # the rule + small noise

# ----------------------------------------------------------------------
# 3. The model: the simplest possible neural network
#    Linear(1 -> 1) means: y_hat = weight * x + bias
#    A "network" can be a single layer. That is fine.
# ----------------------------------------------------------------------
model = torch.nn.Linear(in_features=1, out_features=1)

# ----------------------------------------------------------------------
# 4. How wrong are we?  MSE = mean((prediction - truth)^2)
# ----------------------------------------------------------------------
loss_fn = torch.nn.MSELoss()

# ----------------------------------------------------------------------
# 5. The optimizer: gradient descent, learning rate 0.01
#    It looks at the gradients and nudges weight/bias downhill.
# ----------------------------------------------------------------------
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# ----------------------------------------------------------------------
# 6. Training loop. This is the part you will see in every PyTorch model.
# ----------------------------------------------------------------------
for epoch in range(500):
    # a) Forward pass: guess
    y_hat = model(x)

    # b) Compute the error
    loss = loss_fn(y_hat, y)

    # c) Backpropagation: compute gradients (dLoss/dweight, dLoss/dbias)
    loss.backward()

    # d) Update the parameters
    optimizer.step()

    # e) Reset gradients, otherwise they accumulate
    optimizer.zero_grad()

    # Print every 100 epochs so the output is readable
    if epoch % 100 == 0:
        print(f"epoch {epoch:4d} | loss = {loss.item():.4f}")

# ----------------------------------------------------------------------
# 7. Did it learn? Print what weight and bias it found.
#    We expect weight ~ 2.0 and bias ~ 1.0
# ----------------------------------------------------------------------
w = model.weight.item()
b = model.bias.item()
print(f"\nLearned: y = {w:.2f} * x + {b:.2f}   (expected ~2 and ~1)")

# ----------------------------------------------------------------------
# 8. Use the trained model on a value it never saw
# ----------------------------------------------------------------------
with torch.no_grad():                 # no need for gradients at inference
    prediction = model(torch.tensor([[5.0]]))
print(f"For x = 5 the model predicts {prediction.item():.2f} (real answer 11)")
