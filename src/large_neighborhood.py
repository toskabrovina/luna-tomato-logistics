"""Large Neighborhood Search for weighted 3D matching."""

import argparse
import random
import time
import json
from pathlib import Path

from matching import load_transfers, is_valid, total_weight
from algorithms import improve_two_swap
from two_to_three import improve_two_to_three
from esa_problem import load_udp, CHALLENGE
from vsi.esa import write_submission


def repair(transfers, selected, rng):
    chosen = set(selected)

    earth = {transfers[i].earth for i in chosen}
    moon = {transfers[i].moon for i in chosen}
    destinations = {
        transfers[i].destination for i in chosen
    }

    ordered = sorted(
        range(len(transfers)),
        key=lambda i: (
            transfers[i].weight * rng.uniform(0.95, 1.05)
        ),
        reverse=True,
    )

    for i in ordered:
        t = transfers[i]

        if i in chosen or t.weight <= 0:
            continue

        if (
            t.earth in earth
            or t.moon in moon
            or t.destination in destinations
        ):
            continue

        chosen.add(i)
        earth.add(t.earth)
        moon.add(t.moon)
        destinations.add(t.destination)

    return sorted(chosen)


def large_neighborhood_search(
    transfers, initial, iterations=20, seed=42
):
    rng = random.Random(seed)

    best = sorted(initial)
    assert is_valid(transfers, best)

    best_score = total_weight(transfers, best)

    print(f"Initial score: {best_score:.3f}")

    for iteration in range(iterations):
        if not best:
            remaining = []
        else:
            remove_count = max(1, int(len(best) * 0.05))
            removed = set(rng.sample(best, remove_count))
            remaining = [
                i for i in best if i not in removed
            ]

        candidate = repair(transfers, remaining, rng)

        candidate = improve_two_swap(
            transfers,
            candidate,
            time.perf_counter() + 2,
        )

        candidate = improve_two_to_three(
            transfers,
            candidate,
            time.perf_counter() + 2,
        )

        assert is_valid(transfers, candidate)

        score = total_weight(transfers, candidate)

        if score > best_score:
            best = candidate
            best_score = score
            print(f"New best: {best_score:.3f}")

        print(
            f"Iteration {iteration + 1}/{iterations}: "
            f"{score:.3f} | Best: {best_score:.3f}"
        )

    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    transfers = load_transfers(
        "data/spoc4/ltl/random_harder_5000.txt"
    )

    source = Path(
        "results/best_matching-i_30764.json"
    )

    data = json.loads(source.read_text(encoding="utf-8"))
    entry = data[0] if isinstance(data, list) else data

    vector = entry["decisionVector"]

    if len(vector) != len(transfers):
        raise ValueError("Invalid decision vector length")

    initial = [
        i for i, value in enumerate(vector)
        if value == 1
    ]

    selected = large_neighborhood_search(
        transfers, initial, args.iterations
    )

    vector = [0] * len(transfers)

    for i in selected:
        vector[i] = 1

    udp = load_udp("matching-i")
    fitness = float(udp.fitness(vector)[0])
    weight = total_weight(transfers, selected)

    print(f"Final best: {weight:.3f}")
    print(f"Official ESA fitness: {fitness}")

    if abs(fitness + weight) > 1e-6 or fitness >= 0:
        raise RuntimeError("Official validation failed")

    output = "results/submission_matching-i_lns.json"

    write_submission(
        CHALLENGE, "matching-i", vector, output
    )

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()