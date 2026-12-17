"""Targets and diagnostics for a single candidate list."""

import torch


def ranking_loss(logits, row, target, temperature):
    if target == "selected":
        return torch.nn.functional.cross_entropy(
            logits, logits.new_tensor([row["label"]], dtype=torch.long)
        )
    if target != "teacher" or "scores" not in row:
        raise ValueError(
            "Teacher supervision requires a scored dataset such as data/ranked"
        )
    scores = logits.new_tensor([row["scores"]])
    if scores.shape != logits.shape or not temperature > 0:
        raise ValueError("Need one teacher score per document and positive temperature")
    probabilities = torch.softmax(scores / temperature, dim=-1)
    return torch.nn.functional.cross_entropy(logits, probabilities)


def pair_agreement(predicted, teacher):
    """Fraction of distinct teacher preferences recovered. Model ties get half credit."""
    if len(predicted) != len(teacher):
        raise ValueError("Mismatched score lengths")
    wins = 0.0
    pairs = 0
    for i, si in enumerate(teacher):
        for j, sj in enumerate(teacher):
            if si > sj:
                pairs += 1
                wins += float(predicted[i] > predicted[j]) + 0.5 * (
                    predicted[i] == predicted[j]
                )
    if not pairs:
        raise ValueError("Teacher has no strict preferences")
    return wins / pairs
