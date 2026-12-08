# Luna Tomato Logistics

Algorithm Design & Analysis Project — ESA SpOC 4

## Përshkrimi

Ky projekt trajton problemin e optimizimit të transportit nga Toka drejt Hënës, duke u bazuar në sfidën Luna Tomato Logistics të European Space Agency (ESA).

Qëllimi është maksimizimi i peshës së transportuar, duke respektuar kufizimet e orbitave dhe destinacioneve.

Projekti përfshin tri instanca:

- **Matching I:** 25,000 transfere.
- **Matching II:** 92,103 transfere.
- **Advanced:** optimizimi i trajektoreve orbitale.

Problemi i matching klasifikohet si Maximum Weighted 3-Dimensional Matching dhe është NP-hard.

## Algoritmet

| Algoritmi | Përshkrimi |
|---|---|
| Random Search | Gjenerimi i zgjidhjeve rastësore |
| Greedy | Përzgjedhja sipas peshës |
| Local Search | Përmirësimi përmes zëvendësimeve lokale |
| Randomized Greedy | Ndryshimi rastësor i prioriteteve |
| Multi-start | Kërkimi nga disa zgjidhje fillestare |
| LNS | Destroy-and-repair |
| Adaptive LNS | Përshtatja e madhësisë së lagjes |
| MILP | Eksperiment me optimizim matematikor |
| Upper Bound | Kufiri i sipërm teorik |

Adaptive LNS ndryshon përqindjen e transfereve të larguara nga 5% deri në 30%, varësisht nga progresi i kërkimit.

Për pjesën Advanced janë përdorur Lambert transfers, mid-course corrections dhe numerical refinement.

## Rezultatet

| Algoritmi | Matching I | Matching II |
|---|---:|---:|
| Random Search | 0 | 0 |
| Greedy | 29,791.692 | 63,313.022 |
| Local Search | 30,102.554 | 63,406.194 |
| Adaptive LNS | **31,558.335** | **66,913.514** |
| Upper Bound | 41,561.726 | 89,262.551 |

Krahasuar me Greedy, rezultatet janë përmirësuar me 5.93% në Matching I dhe 5.69% në Matching II.

### Official ESA Fitness

| Problemi | Fitness |
|---|---:|
| Matching I | -31558.335 |
| Matching II | -66913.514 |
| Advanced Trajectory | -194.048923 |

Të tri zgjidhjet janë verifikuar me evaluatorët zyrtarë të ESA-s.

### Performanca e Adaptive LNS

| Instanca | Iteracione | Koha (s) | Peak Python memory (MiB) |
|---|---:|---:|---:|
| Matching I | 30 | 46.04 | 4.12 |
| Matching I | 50 | 71.36 | 4.10 |
| Matching II | 30 | 210.49 | 14.96 |
| Matching II | 100 | 709.29 | 13.63 |

Ekzekutimet janë vazhdim i zgjidhjeve paraprake. Krahasimi nuk është realizuar me buxhete të barabarta kohore dhe algoritmet nuk garantojnë optimumin global.

## Konvergjenca

### Matching I

![Matching I](docs/figures/adaptive_convergence_matching-i.png)

### Matching II

![Matching II](docs/figures/adaptive_convergence_matching-ii.png)

## Struktura e projektit

    src/       # Implementimi i algoritmeve
    tests/     # Testet automatike
    docs/      # Analiza dhe dokumentimi
    results/   # Matjet dhe zgjidhjet
    data/      # Dataset-et
    official/  # Evaluatorët zyrtarë
    vsi/       # Framework ndihmës
    tasks.py

## Instalimi dhe ekzekutimi

Rekomandohet Python 3.11 dhe Conda.

    python tasks.py setup
    python tasks.py data
    python tasks.py test

Benchmark:

    python tasks.py run

Gjenerimi i grafiqeve:

    python src/plot_final_results.py

## Testimi

Projekti ka kaluar me sukses **64 teste automatike**, duke përfshirë validimin e zgjidhjeve, algoritmet e matching, upper bound dhe komponentët e trajektoreve.

## Dokumentimi

- [Algorithm analysis](docs/ALGORITHM_ANALYSIS.md)
- [Problem description](docs/PROBLEM.md)
- [Requirements](docs/REQUIREMENTS.md)
- [Optimization results](docs/OPTIMIZATION_RESULTS.md)
- [Design decisions](docs/DECISIONS.md)
- [Diagrams](docs/DIAGRAMS.md)

## Referencat

- [ESA SpOC 4](https://github.com/esa/SpOC4)
- [VSI Framework](https://github.com/andikuqi/vsi)

ChatGPT është përdorur si mjet ndihmës gjatë implementimit, testimit, identifikimit të gabimeve dhe dokumentimit.