"""Multi-start Local Search for weighted 3D matching."""

import argparse
import random
import time

from algorithms import greedy_indices, improve_two_swap
from matching import load_transfers, is_valid, total_weight
from esa_problem import load_udp, CHALLENGE
from randomized_matching import randomized_greedy
from vsi.esa import write_submission


DATASETS = {
    "matching-i": "random_harder_5000.txt",
    "matching-ii": "random_hard_10000.txt",
}


def multistart_search(transfers, starts=10, seconds=5):
    best = greedy_indices(transfers)
    best_score = total_weight(transfers, best)

    print(f"Initial Greedy: {best_score:.3f}")

    for seed in range(starts):
        rng = random.Random(seed)

        if seed == 0:
            initial = greedy_indices(transfers)
        else:
            initial = randomized_greedy(
                transfers, rng, alpha=0.1
            )

        deadline = time.perf_counter() + seconds

        selected = improve_two_swap(
            transfers, initial, deadline
        )

        assert is_valid(transfers, selected)

        score = total_weight(transfers, selected)

        print(f"Start {seed + 1}/{starts}: {score:.3f}")

        if score > best_score:
            best = selected
            best_score = score
            print(f"New best: {best_score:.3f}")

    return best


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--problem",
        choices=list(DATASETS),
        default="matching-i",
    )

    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=5)

    args = parser.parse_args()

    path = "data/spoc4/ltl/" + DATASETS[args.problem]
    transfers = load_transfers(path)

    selected = multistart_search(
        transfers, args.starts, args.seconds
    )

    vector = [0] * len(transfers)

    for index in selected:
        vector[index] = 1

    udp = load_udp(args.problem)
    fitness = float(udp.fitness(vector)[0])
    weight = total_weight(transfers, selected)

    print(f"Final best: {weight:.3f}")
    print(f"Official ESA fitness: {fitness}")

    if abs(fitness + weight) > 1e-6 or fitness >= 0:
        raise RuntimeError("Official validation failed")

    output = f"results/submission_{args.problem}_multistart.json"

    write_submission(
        CHALLENGE, args.problem, vector, output
    )

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()