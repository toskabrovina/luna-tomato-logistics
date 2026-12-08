"""Adaptive Large Neighborhood Search for both matching instances."""

import argparse
import csv
import json
import math
import random
import time
import tracemalloc
from pathlib import Path

from matching import load_transfers, is_valid, total_weight
from algorithms import improve_two_swap
from two_to_three import improve_two_to_three
from large_neighborhood import repair
from esa_problem import load_udp, CHALLENGE
from vsi.esa import write_submission
from save_best import save_best


DATASETS = {
    "matching-i": "random_harder_5000.txt",
    "matching-ii": "random_hard_10000.txt",
}


def adaptive_search(transfers, initial, iterations, seed):
    rng = random.Random(seed)

    best = sorted(initial)
    best_score = total_weight(transfers, best)

    if not is_valid(transfers, best):
        raise ValueError("Invalid initial solution")

    rates = [0.05, 0.10, 0.15, 0.20, 0.30]
    stagnation = 0
    history = []

    started = time.perf_counter()

    history.append({
        "iteration": 0,
        "seconds": 0.0,
        "destruction_rate": 0.0,
        "candidate_score": best_score,
        "best_score": best_score,
    })

    print(f"Initial score: {best_score:.3f}")

    for iteration in range(1, iterations + 1):

        rate = rates[min(stagnation // 3, len(rates) - 1)]

        if best:
            count = max(1, int(len(best) * rate))
            removed = set(rng.sample(best, count))
        else:
            removed = set()

        remaining = [
            i for i in best if i not in removed
        ]

        candidate = repair(transfers, remaining, rng)

        candidate = improve_two_swap(
            transfers,
            candidate,
            time.perf_counter() + 3,
        )

        candidate = improve_two_to_three(
            transfers,
            candidate,
            time.perf_counter() + 3,
        )

        if not is_valid(transfers, candidate):
            raise RuntimeError("Invalid candidate")

        score = total_weight(transfers, candidate)

        if score > best_score + 1e-9:
            best = candidate
            best_score = score
            stagnation = 0
            print(f"New best: {best_score:.3f}")
        else:
            stagnation += 1

        history.append({
            "iteration": iteration,
            "seconds": time.perf_counter() - started,
            "destruction_rate": rate,
            "candidate_score": score,
            "best_score": best_score,
        })

        print(
            f"Iteration {iteration}/{iterations} | "
            f"Removal: {rate:.0%} | "
            f"Candidate: {score:.3f} | "
            f"Best: {best_score:.3f}"
        )

    return best, history


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--problem",
        choices=list(DATASETS),
        required=True,
    )

    parser.add_argument(
        "--iterations", type=int, default=30
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    problem = args.problem

    transfers = load_transfers(
        "data/spoc4/ltl/" + DATASETS[problem]
    )

    source = Path(f"results/best_{problem}.json")

    data = json.loads(
        source.read_text(encoding="utf-8")
    )

    entry = data[0] if isinstance(data, list) else data
    vector = entry["decisionVector"]

    if len(vector) != len(transfers):
        raise ValueError("Invalid vector length")

    if any(value not in (0, 1) for value in vector):
        raise ValueError("Invalid binary vector")

    initial = [
        i for i, value in enumerate(vector)
        if value == 1
    ]

    udp = load_udp(problem)

    initial_fitness = float(udp.fitness(vector)[0])

    if (
        not math.isfinite(initial_fitness)
        or initial_fitness >= 0
        or abs(initial_fitness + total_weight(
            transfers, initial
        )) > 1e-6
    ):
        raise RuntimeError("Invalid initial fitness")

    tracemalloc.start()
    started = time.perf_counter()

    selected, history = adaptive_search(
        transfers,
        initial,
        args.iterations,
        args.seed,
    )

    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    vector = [0] * len(transfers)

    for i in selected:
        vector[i] = 1

    fitness = float(udp.fitness(vector)[0])
    weight = total_weight(transfers, selected)

    if (
        not math.isfinite(fitness)
        or fitness >= 0
        or abs(fitness + weight) > 1e-6
    ):
        raise RuntimeError("Official validation failed")

    prefix = f"results/{problem}_adaptive_{args.seed}"

    output = prefix + ".json"

    write_submission(
        CHALLENGE, problem, vector, output
    )

    with open(
        prefix + "_history.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=list(history[0])
        )

        writer.writeheader()
        writer.writerows(history)

    metrics = {
        "instance": problem,
        "algorithm": "adaptive_lns",
        "seed": args.seed,
        "iterations": args.iterations,
        "initial_fitness": initial_fitness,
        "fitness": fitness,
        "seconds": elapsed,
        "peak_mb": peak / (1024 * 1024),
        "official_evaluations": 2,
        "candidate_evaluations": args.iterations,
    }

    Path(prefix + "_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"Final score: {weight:.3f}")
    print(f"Official ESA fitness: {fitness}")
    print(f"Runtime: {elapsed:.2f} seconds")
    print(f"Peak memory: {metrics['peak_mb']:.2f} MB")

    save_best(problem, output)


if __name__ == "__main__":
    main()