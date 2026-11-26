# S5.3: Network spread of defensive competition

Run `python -B simulate.py`, then `python -B visualize.py` from this directory. Requirements: Python, NumPy, SciPy, pandas, Numba, Matplotlib and Pillow. Keep the enclosing version7 layout: household utilities, population generation, network construction and random draws are imported from Part 3 and Part 1. No separate survey files or prior simulation outputs are needed.

The analysis pairs no entry, near-threshold entry and far-threshold entry within each local and randomly rewired network. Direct observers of the two candidate sites are fixed across network conditions. The entrant is excluded from every count. The design and independent validation batches each contain 80 populations; the illustration uses the first validation seed (918001).

| Output | Contents |
|---|---|
| Results/settings.json | Payoffs, observation half-life, population settings and seed ranges. |
| Results/replications.csv.gz and summary.csv | Individual replications and group means. Recruitment means at least five competitive choices; sustained competition means at least 50 choices in the last 100 rounds. Indirect recruits are at least two directed observation links from the entrant. Control choices are recorded separately and checked to be zero. |
| Results/trajectories.csv.gz | Mean numbers choosing competition per round in successive 25-round blocks. |
| Results/example_networks.npz | Matched decisions, eight observed-neighbor IDs per resident, entrant IDs, fixed resources and thresholds. Arrays run in figure row order: near/local, near/random, far/local, far/random. Node indices start at zero; round 0 denotes entry. |
| Results/example_round_counts.csv | Counts of other residents choosing competition in each round of the illustration. |
| Figures/network_spread_snapshots.pdf and .png | Snapshots at entry and rounds 250, 750 and 1,500. |
| Figures/network_spread.gif | The same four networks every 25 rounds. |
