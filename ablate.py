"""Does the network need its circles? Keep only the strongest ones, then remove only those.

    python ablate.py seed2
"""
import sys

import torch

from circles import FREQUENCIES, project, strongest
from data import P, all_pairs
from model import ClockNet
from train import RESULTS


@torch.no_grad()
def accuracy_with(model, numbers):
    """Accuracy on all 3,481 questions after swapping in different number embeddings."""
    original = model.embed[:P].clone()
    model.embed[:P] = numbers
    pairs, answers = all_pairs()
    score = (model(pairs).argmax(1) == answers).float().mean().item()
    model.embed[:P] = original
    return score


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "seed2"
    model = ClockNet()
    model.load_state_dict(torch.load(RESULTS / f"{name}.pt"))

    numbers = model.embed.detach()[:P].clone()
    mean = numbers.mean(0)
    order = strongest(numbers)
    print(f"unchanged: {accuracy_with(model, numbers):.1%}")

    for k in range(1, 6):
        part = project(numbers, order[:k])
        kept = accuracy_with(model, mean + part)
        removed = accuracy_with(model, numbers - part)
        print(f"top {k} {order[:k]}: only these {kept:.1%}, without these {removed:.1%}")

    # removing the same number of weak circles should not matter
    rng = torch.Generator().manual_seed(0)
    weak = order[4:]
    scores = []
    for _ in range(20):
        picked = torch.randperm(len(FREQUENCIES) - 4, generator=rng)[:4].tolist()
        scores.append(accuracy_with(model, numbers - project(numbers, [weak[i] for i in picked])))
    print(f"without 4 random other circles: mean {sum(scores) / 20:.1%}, worst {min(scores):.1%}")


if __name__ == "__main__":
    main()
