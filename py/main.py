"""PyTorch port of cmd/main.go, for comparing training speed against nnfs_go.

Mirrors the Go setup: 784-128-64-32-10 MLP, ReLU hidden layers, softmax +
cross-entropy, He (normal) init, plain SGD with lr 0.1, batch size 32,
4 epochs, shuffled training batches. Only the training loop is timed,
same as the Go version.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRAIN_FILE = DATA_DIR / "mnist_train.csv"
TEST_FILE = DATA_DIR / "mnist_test.csv"

NUM_CLASSES = 10
BATCH_SIZE = 32
NUM_EPOCHS = 4
LEARNING_RATE = 0.1


def load_dataset(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    labels = torch.from_numpy(raw[:, 0].astype(np.int64))
    inputs = raw[:, 1:]
    # Same as util.NormalizeMatrix: scale by the largest absolute value.
    largest = max(abs(inputs.min()), inputs.max())
    if largest != 0:
        inputs = inputs / largest
    return torch.from_numpy(np.ascontiguousarray(inputs)), labels


def batches(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool):
    # Equivalent of util.DataLoader: index rows directly instead of using
    # torch.utils.data.DataLoader, which adds per-sample Python overhead.
    n = x.shape[0]
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        b = idx[start : start + batch_size]
        yield x[b], y[b]


def build_model(input_size: int) -> nn.Sequential:
    model = nn.Sequential(
        nn.Linear(input_size, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, NUM_CLASSES),
        # Softmax is folded into nn.CrossEntropyLoss (log-softmax + NLL).
    )
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # He init
            nn.init.zeros_(m.bias)
    return model


def train(model, x, y, device, print_status=True):
    loss_fn = nn.CrossEntropyLoss()  # mean over batch, like CrossEntropy.Value
    opt = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    model.train()
    num_batches = (x.shape[0] + BATCH_SIZE - 1) // BATCH_SIZE
    for epoch in range(NUM_EPOCHS):
        total_loss = 0.0
        for xb, yb in batches(x, y, BATCH_SIZE, shuffle=True):
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if print_status:
            print(f"Epoch: {epoch}, Avg Loss: {total_loss / num_batches:.4f}")


@torch.no_grad()
def evaluate(model, x, y, device) -> float:
    model.eval()
    correct = 0
    for xb, yb in batches(x, y, BATCH_SIZE, shuffle=False):
        pred = model(xb.to(device)).argmax(dim=1)
        correct += (pred == yb.to(device)).sum().item()
    return correct / x.shape[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=None,
                        help="torch intra-op threads (default: torch's choice; use 1 for a single-core comparison)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(args.device)

    x_train, y_train = load_dataset(TRAIN_FILE)
    x_test, y_test = load_dataset(TEST_FILE)

    model = build_model(x_train.shape[1]).to(device)
    print(f"Using {device}, {torch.get_num_threads()} threads")

    start = time.perf_counter()
    train(model, x_train, y_train, device)
    print(f"Training took {time.perf_counter() - start:.3f}s")

    success_rate = evaluate(model, x_test, y_test, device)
    print(f"Test complete with success rate of {success_rate * 100:.1f} %")


if __name__ == "__main__":
    main()
