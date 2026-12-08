"""Generate final experimental figures."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

PROBLEMS = ["matching-i", "matching-ii"]


def plot_convergence(problem):
    times = []
    scores = []
    offset = 0.0

    for seed in [42, 43]:
        path = RESULTS / (
            f"{problem}_adaptive_{seed}_history.csv"
        )

        with path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        for row in rows:
            times.append(
                offset + float(row["seconds"])
            )
            scores.append(
                float(row["best_score"])
            )

        offset = times[-1]

    plt.figure(figsize=(10, 5))

    plt.step(
        times,
        scores,
        where="post",
        color="#2563eb",
        linewidth=2,
        label="Adaptive LNS",
    )

    plt.title(
        f"Adaptive LNS convergence - {problem}"
    )

    plt.xlabel("Cumulative search time (seconds)")
    plt.ylabel("Best transported weight")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"adaptive_convergence_{problem}.png",
        dpi=200,
    )

    plt.close()


def plot_comparison():
    with (RESULTS / "metrics.csv").open(
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    for problem in PROBLEMS:
        algorithms = []
        scores = []

        for row in rows:
            if row["instance"] == problem:
                algorithms.append(row["algorithm"])
                scores.append(-float(row["fitness"]))

        path = RESULTS / (
            f"{problem}_adaptive_43_metrics.json"
        )

        import json

        metrics = json.loads(
            path.read_text(encoding="utf-8")
        )

        algorithms.append("adaptive_lns")
        scores.append(-metrics["fitness"])

        plt.figure(figsize=(9, 5))

        bars = plt.bar(
            algorithms,
            scores,
            color=[
                "#94a3b8",
                "#64748b",
                "#2563eb",
                "#16a34a",
            ],
        )

        plt.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
        )

        plt.title(
            f"Algorithm comparison - {problem}"
        )

        plt.ylabel("Transported weight")
        plt.ylim(0, max(scores) * 1.15)
        plt.grid(axis="y", alpha=0.2)
        plt.tight_layout()

        plt.savefig(
            FIGURES / f"final_comparison_{problem}.png",
            dpi=200,
        )

        plt.close()


def main():
    for problem in PROBLEMS:
        plot_convergence(problem)

    plot_comparison()

    print("Final figures generated successfully.")


if __name__ == "__main__":
    main()