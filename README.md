# flowseed-nids-benchmark

Code, raw results and analysis for the benchmark study *"Few labels, millions of flows: a benchmark of label selection, label propagation and tabular foundation models for attack-family intrusion detection under a per-family chronological split"* (Aaditya Tripathi, Parthiban Krishnamoorthy; School of Computer Science and Engineering, Vellore Institute of Technology).

The study compares 19 label-scarce methods for attack-family classification on four NetFlow-v3 datasets (UNSW-NB15, ToN-IoT, BoT-IoT, CSE-CIC-IDS2018; 66,935,021 flows) with 20 to 500 labels:

- seven selection rules (Random, Margin, k-Center, TypiClust, ProbCover, MaxHerding, FLOWSEED), each with coverage-gated label propagation and as a `-PLAIN` variant trained on the selected labels only;
- five learners on uniformly random labels (supervised backbone, self-training, label spreading, TabPFN v2, TabICL v2);
- an Oracle trained on 500,000 fully labelled pool flows.

All runs use a per-family chronological 60/10/30 split (pool / gap / test), 10 seeds at 50 and 100 labels and 5 seeds elsewhere, on a single NVIDIA Tesla T4 GPU (27 notebook runs, 130.0 GPU hours).

## Layout

| Path | Contents |
|---|---|
| `phase3/src/r3_run.py` | Main benchmark runner (Round 3 and the per-budget ProbCover re-runs). Standalone: downloads its dataset from the UQ research data repository. |
| `phase3/src/r2_run.py` | Round 2 runner (B = 50 and 100). |
| `phase3/src/g0*_run.py`, `g0*_judge.py` | Runs and verdict scripts of the three feasibility gates (global split binary task, global split attack families, per-family split). |
| `phase3/src/a6_count.py`, `phase3/a6_count.txt` | Scorability audit of the per-family chronological split. |
| `phase3/src/r3_report.py` | Result loader (per-budget ProbCover rows replace the stale ones) and summary report. |
| `phase3/results_r2/`, `results_r3/`, `results_r3pc/` | Raw per-run outputs: one CSV row per method, backbone, seed and budget, plus the environment record and the run log. |
| `phase3/results/`, `resultsb/`, `resultsc/` | Raw outputs of the three feasibility gates. |
| `pilot/` | Pilot run on CIC-IDS2017/2018 that fixed the protocol. |
| `paper/analysis.py` | Computes every number, table and figure of the paper from the raw CSVs. |
| `paper/numbers.json`, `paper/tables/`, `paper/figures/` | Outputs of `analysis.py` (figures as 300-dpi PNG and vector PDF). |
| `PROTOCOL.md` | Decision gates and dated amendments, written before the runs they govern, with the verdicts. |

## Reproducing the tables and figures

Python 3.12 with numpy, pandas, scipy (>= 1.11, for `studentized_range`) and matplotlib:

```bash
pip install -r requirements.txt
cd paper
python analysis.py
```

This rewrites `numbers.json`, `tables/` and `figures/` from the CSVs under `phase3/`.

## Re-running the experiments

The runners were executed on Kaggle (Python 3.13, PyTorch 2.11, one Tesla T4, internet on). They install their own pinned TabPFN / TabICL versions and download the NetFlow-v3 data. Example:

```bash
python phase3/src/r3_run.py --help
```

## Data

The NetFlow-v3 datasets are publicly available from the University of Queensland (Luay et al., 2025). CIDDS-001 and LITNET-2020, used only in the split audit, are available from their original authors. No dataset is redistributed here.

## License

MIT, see `LICENSE`.
