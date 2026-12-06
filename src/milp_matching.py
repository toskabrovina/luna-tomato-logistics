"""MILP optimization for weighted 3D matching."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

from src.matching import load_transfers, is_valid, total_weight
from src.esa_problem import load_udp
from vsi.esa import write_submission


ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "matching-i": "random_harder_5000.txt",
    "matching-ii": "random_hard_10000.txt",
}


def solve_milp(transfers, time_limit=60):
    n = len(transfers)

    if n == 0:
        return []

    groups = {}
    rows = []
    cols = []

    for index, transfer in enumerate(transfers):
        keys = (
            ("earth", transfer.earth),
            ("moon", transfer.moon),
            ("destination", transfer.destination),
        )

        for key in keys:
            if key not in groups:
                groups[key] = len(groups)

            rows.append(groups[key])
            cols.append(index)

    matrix = coo_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=(len(groups), n),
    ).tocsc()

    weights = np.array([t.weight for t in transfers])

    result = milp(
        c=-weights,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 0, 1),
        options={
            "time_limit": time_limit,
            "disp": True,
        },
    )

    print("Solver status:", result.message)

    if result.x is None:
        raise RuntimeError("No feasible solution found.")

    selected = [
        int(i) for i in np.flatnonzero(result.x > 0.5)
    ]

    if not is_valid(transfers, selected):
        raise RuntimeError("Invalid matching solution.")

    print("MIP gap:", getattr(result, "mip_gap", None))

    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--problem",
        choices=list(DATASETS),
        default="matching-i",
    )
    parser.add_argument("--time-limit", type=float, default=60)
    args = parser.parse_args()

    path = ROOT / "data" / "spoc4" / "ltl" / DATASETS[args.problem]
    transfers = load_transfers(path)

    print("Problem:", args.problem)
    print("Transfers:", len(transfers))

    selected = solve_milp(transfers, args.time_limit)

    vector = [0] * len(transfers)

    for index in selected:
        vector[index] = 1

    udp = load_udp(args.problem)
    fitness = float(udp.fitness(vector)[0])
    weight = total_weight(transfers, selected)

    print("Selected transfers:", len(selected))
    print("Total weight:", weight)
    print("Official ESA fitness:", fitness)

    if not np.isclose(fitness, -weight) or fitness >= 0:
        raise RuntimeError("Official fitness validation failed.")

    output = ROOT / "results" / f"submission_{args.problem}_milp.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    write_submission(
        "spoc-4-luna-tomato-logistics",
        args.problem,
        vector,
        str(output),
    )

    print("Saved:", output)


if __name__ == "__main__":
    main()