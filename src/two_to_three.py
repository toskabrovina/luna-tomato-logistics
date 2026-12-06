"""Two-to-three local search for weighted 3D matching."""

import time
from itertools import combinations

from matching import is_valid


def compatible(a, b):
    return (
        a.earth != b.earth
        and a.moon != b.moon
        and a.destination != b.destination
    )


def improve_two_to_three(
    transfers, initial_indices, deadline
):
    chosen = set(initial_indices)

    assert is_valid(transfers, sorted(chosen))

    while time.perf_counter() < deadline:
        owner_e = {
            transfers[i].earth: i for i in chosen
        }
        owner_m = {
            transfers[i].moon: i for i in chosen
        }
        owner_d = {
            transfers[i].destination: i for i in chosen
        }

        singles = {}
        pairs = {}

        for i, t in enumerate(transfers):
            if time.perf_counter() >= deadline:
                return sorted(chosen)

            if i in chosen or t.weight <= 0:
                continue

            blockers = frozenset(
                x for x in (
                    owner_e.get(t.earth),
                    owner_m.get(t.moon),
                    owner_d.get(t.destination),
                )
                if x is not None
            )

            if len(blockers) == 1:
                old = next(iter(blockers))
                singles.setdefault(old, []).append(i)

            elif len(blockers) == 2:
                pairs.setdefault(blockers, []).append(i)

        improved = False

        for blockers, candidates in pairs.items():
            if time.perf_counter() >= deadline:
                return sorted(chosen)

            old_a, old_b = sorted(blockers)

            pool = (
                candidates
                + singles.get(old_a, [])
                + singles.get(old_b, [])
            )

            pool = sorted(
                set(pool),
                key=lambda i: transfers[i].weight,
                reverse=True,
            )[:20]

            old_weight = (
                transfers[old_a].weight
                + transfers[old_b].weight
            )

            for a, b, c in combinations(pool, 3):
                if time.perf_counter() >= deadline:
                    return sorted(chosen)

                new_weight = (
                    transfers[a].weight
                    + transfers[b].weight
                    + transfers[c].weight
                )

                if new_weight <= old_weight + 1e-9:
                    continue

                if not (
                    compatible(transfers[a], transfers[b])
                    and compatible(transfers[a], transfers[c])
                    and compatible(transfers[b], transfers[c])
                ):
                    continue

                chosen.difference_update(blockers)
                chosen.update((a, b, c))

                improved = True
                break

            if improved:
                break

        if not improved:
            break

    result = sorted(chosen)
    assert is_valid(transfers, result)

    return result