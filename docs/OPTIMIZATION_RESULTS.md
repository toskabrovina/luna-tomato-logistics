\# Matching I - Optimization Results



\## Algorithm Comparison



| Algorithm | ESA Fitness |

|---|---:|

| Random Search | 0.000 |

| Greedy | -29791.692 |

| Local Search | -30102.554 |

| Multi-start Local Search | -30764.940 |

| Large Neighborhood Search | -31396.821 |



\## Large Neighborhood Search



The algorithm uses a destroy-and-repair strategy:



1\. Remove 5% of selected transfers.

2\. Rebuild using randomized greedy selection.

3\. Apply one-to-one and one-to-two swaps.

4\. Apply two-to-three swaps.

5\. Accept only improving solutions.



\## Results



\- Initial score: 30764.940

\- Final score: 31396.821

\- Improvement: 631.881 (2.05%)

\- Iterations: 20

\- Random seed: 42

\- Official ESA fitness: -31396.821



\## Limitations



\- Stagnation after iteration 10.

\- Fixed destruction rate.

\- Restricted candidate pool.

\- Global optimality is not guaranteed.



\## Future Improvements



\- Adaptive destruction rates.

\- Conflict-based transfer removal.

\- Multiple random seeds.

\- Larger search neighborhoods.



