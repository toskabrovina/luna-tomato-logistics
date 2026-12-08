# Analiza e algoritmeve

## 1. Kompleksiteti i problemit

Luna Tomato Logistics, në pjesën Matching, përfaqëson problemin Maximum Weighted 3-Dimensional Matching.

Secili transfer përmban një orbitë të Tokës, një orbitë të Hënës, një destinacion dhe një peshë. Qëllimi është maksimizimi i peshës totale pa përsëritur elementet brenda secilit grup.

Problemi është NP-hard, pasi për rastin kur të gjitha peshat janë 1, reduktohet në problemin klasik të përputhjes maksimale tredimensionale.

## 2. Notacionet

- n — numri i transfereve.
- s — numri i transfereve të zgjedhura.
- q — numri i kandidatëve të vlerësuar.
- k — madhësia e listës së kandidatëve lokalë.
- r — numri i raundeve të kërkimit lokal.
- m — numri i nisjeve të Multi-start.
- t — numri i iteracioneve të LNS.
- v — numri i elementeve të ndryshme.
- C_local — kostoja e kërkimit lokal.

## 3. Random Search

Gjeneron zgjidhje rastësore dhe ruan kandidatin me fitness më të mirë.

    best = empty
    while time remains:
        candidate = random_solution()
        if fitness(candidate) < fitness(best):
            best = candidate
    return best

Kompleksiteti kohor: O(q × n), duke supozuar vlerësim linear.

Kompleksiteti hapësinor: O(n).

Në të dyja instancat, Random Search ka rezultuar me fitness 0, duke treguar vështirësinë e gjenerimit rastësor të zgjidhjeve të vlefshme.

## 4. Greedy

Transferet renditen sipas peshës dhe përzgjidhen vetëm nëse nuk krijojnë konflikte.

    sort transfers by decreasing weight
    selected = empty

    for transfer in transfers:
        if weight > 0 and no conflicts:
            selected.add(transfer)

    return selected

Kompleksiteti kohor: O(n log n).

Kompleksiteti hapësinor: O(n).

Përparësia kryesore është shpejtësia, ndërsa mangësia është se vendimet lokale mund të pengojnë arritjen e një rezultati më të mirë global.

## 5. Local Search

Përmirëson një zgjidhje ekzistuese përmes zëvendësimeve lokale.

    solution = greedy(transfers)

    while time remains:
        find improving replacement

        if replacement exists:
            apply replacement
        else:
            break

    return solution

Janë implementuar lagjet 1-me-1 dhe 1-me-2, si dhe një metodë e veçantë 2-me-3.

Për kërkimin 1-me-2, një kufi i përafërt kohor është O(r × (n log n + s × k²)).

Për 2-me-3, kontrollimi i kombinimeve të një liste me k kandidatë kushton O(k³). Kostoja totale varet nga numri i grupeve dhe raundeve.

Hapësira ndihmëse është O(n), duke konsideruar strukturat e kandidatëve dhe hartat e konflikteve.

## 6. Randomized Greedy

Ndryshon prioritetin e transfereve me një faktor rastësor për të krijuar zgjidhje të ndryshme fillestare.

    assign randomized priority to each transfer
    sort transfers by priority

    for transfer in transfers:
        if weight > 0 and no conflicts:
            select transfer

    return selected

Kompleksiteti kohor: O(n log n).

Kompleksiteti hapësinor: O(n).

## 7. Multi-start

Ekzekuton kërkimin lokal nga disa zgjidhje fillestare.

    best = greedy(transfers)

    for each start:
        initial = generate_initial_solution()
        candidate = local_search(initial)

        if candidate is better:
            best = candidate

    return best

Kompleksiteti kohor: O(m × (n log n + C_local)).

Kompleksiteti hapësinor: O(n), kur ekzekutimet realizohen njëra pas tjetrës.

## 8. Large Neighborhood Search

LNS përdor strategjinë destroy-and-repair për të eksploruar zgjidhje përtej zëvendësimeve lokale.

    best = initial_solution

    for each iteration:
        partial = remove 5% of selected transfers
        candidate = repair(partial)
        candidate = improve_local(candidate)

        if candidate is better:
            best = candidate

    return best

Kompleksiteti kohor: O(t × (n log n + C_local)).

Kompleksiteti hapësinor: O(n).

## 9. Adaptive Large Neighborhood Search

Përmirësimi kryesor i projektit është përshtatja e madhësisë së lagjes në varësi të progresit.

    best = initial_solution
    stagnation = 0
    rates = [5%, 10%, 15%, 20%, 30%]

    for each iteration:
        rate = rates[min(stagnation / 3, 4)]
        partial = destroy(best, rate)
        candidate = repair(partial)
        candidate = improve_local(candidate)

        if candidate is better:
            best = candidate
            stagnation = 0
        else:
            stagnation = stagnation + 1

    return best

Në përzgjedhjen e përqindjes përdoret pjesëtimi i plotë.

Kompleksiteti kohor: O(t × (n log n + C_local)).

Kompleksiteti hapësinor: O(n + t), duke përfshirë historikun e konvergjencës.

Kjo strategji ruan rezultatin më të mirë dhe mundëson eksplorim më të gjerë kur kërkimi stagnon.

## 10. Upper Bound

Për secilin grup llogaritet pesha maksimale për çdo element. Minimumi i tri shumave përfaqëson kufirin e sipërm.

    for transfer in transfers:
        update maximum Earth weight
        update maximum Moon weight
        update maximum destination weight

    return min(sum_earth, sum_moon, sum_destination)

Kompleksiteti kohor: O(n).

Kompleksiteti hapësinor: O(v).

## 11. MILP

Problemi është modeluar edhe me variabla binare, funksion objektiv linear dhe kufizime për konfliktet.

Në rastin më të keq, kërkimi i zgjidhjes së saktë mund të kërkojë kohë eksponenciale. Përdorimi i memories varet nga solver-i dhe procesi i kërkimit.

Eksperimentet me MILP nuk arritën të tejkalonin heuristikat brenda kohës së testuar.

## 12. Advanced Trajectory Matching

Për ndërtimin e trajektoreve janë përdorur Lambert transfers dhe korrigjime numerike gjatë fluturimit.

    generate orbital configurations
    calculate candidate trajectories
    refine mid-course correction
    check fuel and orbital constraints
    evaluate using official ESA fitness
    preserve best valid trajectory

Për a konfigurime, b iteracione numerike dhe kosto C të propagimit orbital, një model i thjeshtuar i kostos është O(a × b × C).

Kompleksiteti i saktë varet nga metodat numerike, tolerancat dhe numri i vlerësimeve të trajektores.

Rezultati i verifikuar: -194.04892254026709.

## 13. Analiza teorike dhe eksperimentale

| Algoritmi | Matching I (s) | Matching II (s) |
|---|---:|---:|
| Random Search | 10.0678 | 10.1589 |
| Greedy | 0.5925 | 2.0142 |
| Local Search | 10.2036 | 10.7898 |
| Adaptive LNS, seed 42 | 46.04 | 210.49 |
| Adaptive LNS, seed 43 | 71.36 | 709.29 |

Greedy është metoda më e shpejtë nga algoritmet e matura në tabelë që kanë prodhuar fitness negativ.

Adaptive LNS ka arritur rezultatet më të mira, por me kosto më të lartë kohore.

Krahasimi nuk është realizuar me buxhete të barabarta kohore. Gjithashtu, Adaptive LNS fillon nga zgjidhje të optimizuara paraprakisht.

Dy instancat nuk janë të mjaftueshme për të konfirmuar eksperimentalisht kompleksitetin asimptotik.

## 14. Rezultatet finale

| Problemi | Fitness zyrtar |
|---|---:|
| Matching I | -31558.335 |
| Matching II | -66913.514 |
| Advanced | -194.048923 |

Të tri zgjidhjet janë verifikuar me evaluatorët zyrtarë të ESA-s.

Algoritmet heuristike nuk garantojnë optimumin global.