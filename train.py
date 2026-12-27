"""Train the network and log when it memorises and when it generalises.

    python train.py --seed 0
    python train.py --seed 0 --weight-decay 0      control: no pressure to keep weights small
    python train.py --seed 0 --shuffle-answers     control: no rule to find
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from circles import circle_shares, strongest
from data import P, split
from model import ClockNet

RESULTS = Path(__file__).parent / "results"


def accuracy(logits, answers):
    return (logits.argmax(1) == answers).float().mean().item()


def log_steps(max_steps):
    """Dense at the start, where things move fast, then every 250 steps."""
    early = {round(10 ** (i / 16)) for i in range(80)}
    return {0} | early | set(range(0, max_steps + 1, 250))


def first_step(log, key, threshold=0.99):
    return next((row["step"] for row in log if row[key] > threshold), None)


def train(seed, weight_decay, max_steps, shuffle_answers):
    torch.manual_seed(seed)
    x_train, y_train, x_test, y_test = split(seed, shuffle_answers=shuffle_answers)
    model = ClockNet()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=weight_decay, betas=(0.9, 0.98)
    )

    log = []
    solved_at = None
    log_at = log_steps(max_steps)

    for step in range(max_steps + 1):
        if step in log_at:
            with torch.no_grad():
                train_logits, test_logits = model(x_train), model(x_test)
            log.append({
                "step": step,
                "train_acc": accuracy(train_logits, y_train),
                "test_acc": accuracy(test_logits, y_test),
                "train_loss": F.cross_entropy(train_logits, y_train).item(),
                "test_loss": F.cross_entropy(test_logits, y_test).item(),
            })
            # once it is solved, keep going a little so the plot shows it stays solved
            if solved_at is None and log[-1]["test_acc"] > 0.999:
                solved_at = step
            if solved_at is not None and step >= solved_at * 1.35 + 500:
                break

        if step < max_steps:
            loss = F.cross_entropy(model(x_train), y_train)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--shuffle-answers", action="store_true")
    parser.add_argument("--name", help="file name for the results, default is built from the options")
    args = parser.parse_args()

    name = args.name or f"seed{args.seed}"
    if not args.name and args.weight_decay == 0:
        name += "-nodecay"
    if not args.name and args.shuffle_answers:
        name += "-shuffled"

    torch.set_num_threads(1)  # the network is so small that more threads only slow it down
    start = time.time()
    model, log = train(args.seed, args.weight_decay, args.steps, args.shuffle_answers)

    numbers = model.embed.detach()[:P]
    result = {
        "seed": args.seed,
        "weight_decay": args.weight_decay,
        "shuffle_answers": args.shuffle_answers,
        "memorised_at": first_step(log, "train_acc"),
        "generalised_at": first_step(log, "test_acc"),
        "final_test_acc": log[-1]["test_acc"],
        "circles": circle_shares(numbers),
        "log": log,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), RESULTS / f"{name}.pt")

    print(f"{name}: memorised at {result['memorised_at']}, generalised at {result['generalised_at']}")
    print(f"test accuracy {result['final_test_acc']:.1%} after {log[-1]['step']} steps, {time.time() - start:.0f}s")
    print(f"strongest circles: {strongest(numbers)[:4]}")


if __name__ == "__main__":
    main()
