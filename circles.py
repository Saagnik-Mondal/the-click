"""Look for circles in the number embeddings.

If the network puts the 59 numbers around a circle, their embeddings follow a cosine and a
sine of some frequency. There are 29 possible frequencies on a 59-hour clock.
"""
import math

import torch

from data import P

FREQUENCIES = range(1, P // 2 + 1)


def waves(freqs):
    """Cosine and sine columns for each frequency, scaled to length 1."""
    n = torch.arange(P).float()
    columns = []
    for f in freqs:
        angle = 2 * math.pi * f * n / P
        columns.append(torch.cos(angle) * math.sqrt(2 / P))
        columns.append(torch.sin(angle) * math.sqrt(2 / P))
    return torch.stack(columns, dim=1)


def project(numbers, freqs):
    """The part of the (centred) embeddings that lies on the given circles."""
    basis = waves(freqs)
    centred = numbers - numbers.mean(0)
    return basis @ (basis.T @ centred)


def circle_shares(numbers):
    """How much of the embedding each frequency explains, as {frequency: share}."""
    total = ((numbers - numbers.mean(0)) ** 2).sum()
    return {f: ((project(numbers, [f]) ** 2).sum() / total).item() for f in FREQUENCIES}


def strongest(numbers):
    """Frequencies ordered from strongest circle to weakest."""
    shares = circle_shares(numbers)
    return sorted(FREQUENCIES, key=lambda f: -shares[f])
