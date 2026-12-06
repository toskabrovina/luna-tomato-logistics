"""Preserve the best officially evaluated matching solution."""

import argparse
import json
import math
import shutil
from pathlib import Path

from esa_problem import load_udp


ROOT = Path(__file__).resolve().parent.parent


def evaluate(path, udp):
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = data[0] if isinstance(data, list) else data
    vector = entry["decisionVector"]

    if len(vector) != len(udp.get_bounds()[0]):
        raise ValueError("Invalid decision vector length")

    if any(value not in (0, 1) for value in vector):
        raise ValueError("Invalid binary decision vector")

    score = float(udp.fitness(vector)[0])

    if not math.isfinite(score) or score >= 0:
        raise ValueError("Invalid official fitness")

    return score


def save_best(problem, candidate):
    udp = load_udp(problem)

    candidate = Path(candidate)
    target = ROOT / "results" / f"best_{problem}.json"

    candidate_score = evaluate(candidate, udp)

    print(f"Candidate fitness: {candidate_score:.3f}")

    if target.exists():
        current_score = evaluate(target, udp)

        print(f"Current best: {current_score:.3f}")

        if candidate_score >= current_score:
            print("Existing best preserved.")
            return

        backup = target.with_name(
            f"{target.stem}_previous.json"
        )

        shutil.copy2(target, backup)

    temporary = target.with_suffix(".tmp")
    shutil.copy2(candidate, temporary)
    temporary.replace(target)

    print(f"New best saved: {target}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--problem",
        choices=["matching-i", "matching-ii"],
        required=True,
    )

    parser.add_argument("--candidate", required=True)

    args = parser.parse_args()

    save_best(args.problem, args.candidate)


if __name__ == "__main__":
    main()