"""Benchmark matching algorithms using official ESA fitness."""

from __future__ import annotations

import argparse
import math
import random

from vsi.esa import write_submission
from vsi.experiment import run_experiments

from algorithms import ALGORITHMS
from esa_problem import CHALLENGE, load_udp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--budget", type=float, default=10.0
    )

    parser.add_argument(
        "--seed", type=int, default=0
    )

    parser.add_argument(
        "--problems",
        nargs="+",
        default=["matching-i", "matching-ii"],
        choices=["matching-i", "matching-ii"],
    )

    args = parser.parse_args(argv)

    if args.budget <= 0:
        parser.error("Budget must be positive")

    instances = {
        problem: load_udp(problem)
        for problem in args.problems
    }

    best_fitness = {}

    def wrap(algo):
        def run(udp, meter):
            return algo(
                udp,
                args.budget,
                meter,
                random.Random(args.seed),
            )

        return run

    def score(inst_name, udp, vectors):
        if not vectors:
            return {"fitness": None}

        scores = [
            float(udp.fitness(vector)[0])
            for vector in vectors
        ]

        best_index = min(
            range(len(scores)),
            key=lambda i: scores[i],
        )

        fitness = scores[best_index]

        if not math.isfinite(fitness):
            raise ValueError("Non-finite fitness")

        previous = best_fitness.get(
            inst_name, float("inf")
        )

        if fitness < 0 and fitness < previous:
            best_fitness[inst_name] = fitness

            write_submission(
                CHALLENGE,
                inst_name,
                vectors[best_index],
                f"results/submission_{inst_name}.json",
            )

        return {"fitness": fitness}

    run_experiments(
        {
            name: wrap(algo)
            for name, algo in ALGORITHMS.items()
        },
        instances,
        score,
    )


if __name__ == "__main__":
    main()