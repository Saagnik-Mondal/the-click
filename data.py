import torch

P = 59  # hours on the clock


def all_pairs():
    """Every question (a, b) and its answer (a + b) mod P."""
    pairs = torch.cartesian_prod(torch.arange(P), torch.arange(P))
    answers = (pairs[:, 0] + pairs[:, 1]) % P
    return pairs, answers


def split(seed, train_share=0.4, shuffle_answers=False):
    """Random train/test split. With shuffle_answers there is no rule left to learn."""
    rng = torch.Generator().manual_seed(seed)
    pairs, answers = all_pairs()
    if shuffle_answers:
        answers = answers[torch.randperm(len(answers), generator=rng)]

    order = torch.randperm(len(pairs), generator=rng)
    cut = int(train_share * len(pairs))
    train, test = order[:cut], order[cut:]
    return pairs[train], answers[train], pairs[test], answers[test]
