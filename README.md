# flowseed-nids-benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25065590.svg)](https://doi.org/10.5281/zenodo.25065590)

Code, raw results and analysis for the benchmark study *"Few labels, millions of flows: a benchmark of label selection, label propagation and tabular foundation models for attack-family intrusion detection under a per-family chronological split"* (Aaditya Tripathi, Parthiban Krishnamoorthy; School of Computer Science and Engineering, Vellore Institute of Technology).

The study compares 19 label-scarce methods for attack-family classification on four NetFlow-v3 datasets (UNSW-NB15, ToN-IoT, BoT-IoT, CSE-CIC-IDS2018; 66,935,021 flows) with 20 to 500 labels:

- seven selection rules (Random, Margin, k-Center, TypiClust, ProbCover, MaxHerding, FLOWSEED), each with coverage-gated label propagation and as a `-PLAIN` variant trained on the selected labels only;
- five learners on uniformly random labels (supervised backbone, self-training, label spreading, TabPFN v2, TabICL v2);
- an Oracle trained on 500,000 fully labelled pool flows.

All runs use a per-family chronological 60/10/30 split (pool / gap / test, ordered by flow start time within each attack family separately, with no global cut across families), 10 seeds at 50 and 100 labels and 5 seeds elsewhere, on a single NVIDIA Tesla T4 GPU (27 notebook runs, 130.0 GPU hours).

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
| `paper/analysis.py` | Computes every result number, result table and result figure of the paper from the raw CSVs. |
| `paper/split_schematic.py` | Draws Fig. 1, the schematic of the per-family chronological split (reads no data). |
| `paper/architecture_diagram.py` | Draws Fig. 2, the overall four-stage benchmark pipeline (reads no data). |
| `paper/numbers.json`, `paper/tables/`, `paper/figures/` | Outputs of `analysis.py` (figures as 300-dpi PNG and vector PDF). |
| `PROTOCOL.md` | Decision gates and dated amendments, written before the runs they govern, with the verdicts. |

## Reproducing the tables and figures

Python 3.12 with numpy, pandas, scipy (>= 1.11, for `studentized_range`) and matplotlib:

```bash
pip install -r requirements.txt
cd paper
python analysis.py
```

This rewrites `numbers.json`, `tables/` and `figures/` from the CSVs under `phase3/`. Figs. 1 and 2 are drawn separately:

```bash
python split_schematic.py
python architecture_diagram.py
```

## Map of the manuscript's figures and tables

Numbering follows the submitted manuscript. Every number quoted in the text is in `paper/numbers.json`.

| Item | Content | Produced by | Output |
|---|---|---|---|
| Fig. 1 | Per-family chronological split (schematic) | `python split_schematic.py` | `figures/split_schematic.pdf/.png` |
| Fig. 2 | Overall benchmark pipeline (schematic) | `python architecture_diagram.py` | `figures/architecture_pipeline.pdf/.png` |
| Fig. 3 | Critical-difference diagram, B = 50 and 100 | `python analysis.py` | `figures/cd_diagram.pdf/.png` |
| Fig. 4 | Mean effect of propagation by dataset and budget | `python analysis.py` | `figures/propagation.pdf/.png` |
| Fig. 5 | Macro-F1 against the label budget | `python analysis.py` | `figures/budget_curves.pdf/.png` |
| Fig. 6 | Recall per attack family at B = 100 | `python analysis.py` | `figures/family_recall.pdf/.png` |
| Table 1 | Comparison with prior studies | Written from the cited papers | - |
| Table 2 | Data sources, scored families, cross-family overlap | `python analysis.py` (counts from `phase3/a6_count.txt`) | `tables/datasets.tex/.csv` |
| Table 3 | Specification of the 19 methods | Written from `phase3/src/r3_run.py` and Amendment A7 in `PROTOCOL.md` | - |
| Table 4 | Reproducibility summary | Written from `numbers.json` | - |
| Table 5 | Protocol history | Written from `PROTOCOL.md` | - |
| Table 6 | Macro-F1 at B = 50 and 100 | `python analysis.py` | `tables/main_f1.tex/.csv` |
| Table 7 | Average ranks | `python analysis.py` | `tables/ranks.tex/.csv` |
| Table 8 | MCC at B = 50 and 100 | `python analysis.py` | `tables/main_mcc.tex/.csv` |
| Table 9 | Effect of propagation | `python analysis.py` | `tables/propagation.tex/.csv` |
| Table 10 | Macro-F1 at B = 20, 200 and 500 | `python analysis.py` | `tables/curve_f1.tex/.csv` |
| Table 11 | Random split against the per-family chronological split | `python analysis.py` | `tables/split_check.tex/.csv` |
| Table 12 | Coverage diagnostics of FLOWSEED | `python analysis.py` | `tables/flowseed_diag.tex/.csv` |
| Table 13 | Runtime and memory of the shared stages | `python analysis.py` | `tables/stages.tex/.csv` |
| Table 14 | Selection time per rule | `python analysis.py` | `tables/selection_secs.tex/.csv` |
| Table 15 | Recommendations by label budget | Written from Tables 6-9 and Fig. 5 | - |
| Algorithm 1 | FLOWSEED selection and propagation | Implemented in `phase3/src/r3_run.py` | - |

The 5,196 result rows behind Tables 6-14 and Figs. 3-6 are the CSVs under `phase3/results_r2/`, `results_r3/` and `results_r3pc/`, loaded by `phase3/src/r3_report.py` (1,680 rows from Round 2, 3,196 from Round 3, 320 from the ProbCover re-runs, which replace the superseded rows). Seeds, budgets and every setting of a run are fixed in the runner scripts and recorded in each run's `*env.json` and log.

## Re-running the experiments

The runners were executed on Kaggle (Python 3.13, PyTorch 2.11, one Tesla T4, internet on). They install their own pinned TabPFN / TabICL versions and download the NetFlow-v3 data. Example:

```bash
python phase3/src/r3_run.py --help
```

## Data

No dataset is redistributed here; download each from its publisher.

- **NetFlow-v3** (NF-UNSW-NB15-v3, NF-ToN-IoT-v3, NF-BoT-IoT-v3, NF-CSE-CIC-IDS2018-v3; Luay et al., 2025): published by the University of Queensland in its Research Data Manager. The runners download them automatically through `https://api.rdm.uq.edu.au/datasets/<uuid>/download`; the dataset identifiers and the expected zip sizes are in the `UQ` table at the top of `phase3/src/r3_run.py`, and a download whose size differs stops the run.
- **CIDDS-001** (Ring et al.) and **LITNET-2020** (Damasevicius et al.), used only in the split audit: available from their original authors. `phase3/src/a6_count.py` expects `cidds001/CIDDS-001.zip` and `litnet2020/ALLinONE.zip` under the data folder given on its command line.

## Citing

Version 1.0.0 of this repository, the version used in the manuscript, is archived on Zenodo: [10.5281/zenodo.25065590](https://doi.org/10.5281/zenodo.25065590). To cite the code and results, cite that DOI; to cite the study, cite the manuscript.

```bibtex
@misc{tripathi2026flowseedcode,
  author = {Tripathi, Aaditya},
  title = {aaditripi18/flowseed-nids-benchmark: v1.0.0},
  year = {2026},
  publisher = {Zenodo},
  version = {v1.0.0},
  doi = {10.5281/zenodo.25065590}
}
```

## License

MIT, see `LICENSE`.
