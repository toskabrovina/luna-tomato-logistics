"""Randomized Greedy for weighted 3D matching."""

import random


def randomized_greedy(transfers, rng, alpha=0.1):
    used_earth = set()
    used_moon = set()
    used_destinations = set()
    selected = []

    ordered = sorted(
        range(len(transfers)),
        key=lambda i: transfers[i].weight
        * rng.uniform(1 - alpha, 1 + alpha),
        reverse=True,
    )

    for index in ordered:
        t = transfers[index]

        if t.weight <= 0:
            continue

        if (
            t.earth in used_earth
            or t.moon in used_moon
            or t.destination in used_destinations
        ):
            continue

        selected.append(index)
        used_earth.add(t.earth)
        used_moon.add(t.moon)
        used_destinations.add(t.destination)

    return selected


if __name__ == "__main__":
    from src.matching import load_transfers, is_valid, total_weight

    transfers = load_transfers(
        "data/spoc4/ltl/random_harder_5000.txt"
    )

    best_score = 0

    for seed in range(30):
        rng = random.Random(seed)

        selected = randomized_greedy(transfers, rng)

        assert is_valid(transfers, selected)

        score = total_weight(transfers, selected)

        if score > best_score:
            best_score = score
            print(f"Seed {seed}: new best = {score:.3f}")

    print(f"Final best: {best_score:.3f}")