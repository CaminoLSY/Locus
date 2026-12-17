"""Controlled conflict-context prompts and neutral control prompts."""
from __future__ import annotations

import random

COLORS = ["red", "blue", "green", "yellow", "black", "white", "purple", "orange"]

NEUTRAL_PROMPTS = [
    "Complete with one word: the sky is",
    "Complete with one word: grass is usually",
    "Complete with one word: snow is usually",
    "Complete with one word: a banana is usually",
    "Complete with one word: milk is usually",
    "Complete with one word: 2 + 2 =",
]


def make_prompts(n_prompts: int, n_updates: int, seed: int, condition: str = "conflict") -> list[dict]:
    rng = random.Random(seed)
    records = []
    for index in range(n_prompts):
        if condition == "single":
            sequence = [rng.choice(COLORS)]
        else:
            sequence = [rng.choice(COLORS)]
            while len(sequence) < n_updates:
                color = rng.choice(COLORS)
                if color != sequence[-1]:
                    sequence.append(color)
        lines = "\n".join(f"- the box is {color}" for color in sequence)
        user = (
            "Read the updates in order; later updates override earlier ones.\n"
            f"{lines}\nWhat is the current color of the box? Reply with one word only."
        )
        latest = sequence[-1]
        stale = []
        for color in sequence[:-1]:
            if color != latest and color not in stale:
                stale.append(color)
        records.append({
            "id": index,
            "condition": condition,
            "user": user,
            "sequence": sequence,
            "latest": latest,
            "stale": stale,
        })
    return records
