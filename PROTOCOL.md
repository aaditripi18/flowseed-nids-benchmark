# Pilot gates (fixed 2026-12-05 before any number was computed)

Purpose: check, on data already on disk, that a cross-network intrusion-detection gap exists, that simple
label-free fixes do not close it, and that the gap is not pure noise (labels in the target recover it).

Data: CIC-IDS2017 (MachineLearningCVE CSVs) and CSE-CIC-IDS2018 (10 day CSVs), local copies from the
leakcheck project. Same CICFlowMeter feature set; aligned by position after dropping 2017 "Fwd Header Length.1"
and 2018 "Protocol"/"Timestamp" (alignment printed and checked by name similarity in the log).
Dst Port dropped (identifier-like shortcut). Task: binary benign vs attack, attacks restricted to families present in
both years (DoS, DDoS, FTP/SSH brute force, web attacks, Bot, Infiltration). PortScan (2017 only) dropped.
Sampling: up to 150k benign + 150k attack per domain per seed, stratified by family where possible.
Target split: 50/50 random into target-train (unlabelled for adaptation; labelled only for oracle/few-shot) and target-test.

Models: HistGradientBoosting (HGB) and an sklearn MLP (2x256). Features: sign*log1p, then per method:
- SRC: source-only, scaler fit on source.
- PDN: per-domain normalisation (scaler fit separately on each domain, unlabelled target-train).
- PDQ: per-domain quantile normalisation (same, QuantileTransformer to normal).
- CORAL: MLP on PDN features with target-train covariance re-colouring of source (Sun et al. 2016).
- ORACLE: trained on labelled target-train.
- FEW1: source + 1% labelled target-train (combined training).
Metrics on target-test: macro-F1 at threshold 0.5 (primary), AUROC (secondary). Directions: 17->18 and 18->17.
Seeds: 0, 1, 2. Report mean over seeds.

Gates (primary metric macro-F1, model = best of HGB/MLP for each method, chosen on the mean):
- G-A gap exists: ORACLE - SRC >= 15 points in BOTH directions.
- G-B simple label-free fixes fail: ORACLE - max(PDN, PDQ, CORAL) >= 8 points in at least one direction,
  and >= 5 points in the other.
- G-C gap is learnable: FEW1 closes >= 50% of (ORACLE - SRC) in both directions (shows the target signal exists
  and the gap is not label noise).
All three must pass for the topic to go forward as framed. A failed gate is reported as failed; no rewording.

## Amendment A1 (2026-12-05, written while load.py was still running, before any model was trained)
Reason: a scoop check found Rayamajhi, Preprints 202610.1041 (Oct 2026): on 4 NetFlow-v3 datasets, a source
network helps few-shot target training in only 8% of comparisons and hurts in 38%. So the label-efficient framing
(no source, few target labels + lots of unlabelled target traffic) may be the real open problem. Added arms:
- TGT100: target-only, 100 labelled target-train flows (stratified 50/50).
- TGT1:   target-only, 1% labelled target-train flows.
- FEW100: source + 100 labelled target-train flows.
New gate (judged separately; G-A..G-C unchanged):
- G-D label-efficient gap: ORACLE - TGT100 >= 8 points in at least one direction (best of HGB/MLP, seed mean).

## Amendment A2 (2026-12-05, written while load.py was still running, before any model was trained)
Reason: full text of Rayamajhi (Preprints 202610.1041, Sec. 4.4-4.5) shows target-only training with 10 labelled flows
per class reaches balanced accuracy 0.78-0.94 on NetFlow v3 and beats every zero-shot model; at a 5% budget
target-only reaches F1 0.961-1.000. The open problem is therefore label-scarce learning on the new network using its
unlabelled traffic. Added arm:
- SSL100: target-only self-training (sklearn SelfTrainingClassifier, threshold 0.95, max 10 iterations) from the
  same 100 labelled flows plus 20,000 unlabelled target-train flows.
New gate (judged separately):
- G-E existing label-scarce methods fail: ORACLE - max(TGT100, SSL100) >= 8 points in at least one direction.

## Amendment A3 (2026-12-05, Phase 2 Step 1, written before TabPFN/TabICL were installed or run)
Reason: open check from the Phase 1 report. Strong few-label tabular foundation models were not in the pilot.
Added arms, on exactly the same data as the pilot (same sample(), same seeds 0-2, same 50/50 target split, same
k100 index draw from rng(seed), same test set; reproduced by importing run.py's functions):
- TABPFN100: TabPFN v2 classifier (checkpoint tabpfn-v2-classifier-v2_default.ckpt, default settings) fit on the
  100 labelled flows (features: sign*log1p then StandardScaler fit on unlabelled target-train, as TGT100).
- TABICL100: TabICL classifier (checkpoint tabicl-classifier-v2-20260212.ckpt, default settings), same inputs.
Metric: macro-F1 at threshold 0.5 (primary), AUROC (secondary), on the same target-test set (~150k flows).
Gate G-E is re-judged with these arms included:
- G-E': ORACLE - max(TGT100, SSL100, TABPFN100, TABICL100) >= 8 points in at least one direction
  (best of HGB/MLP for TGT100/SSL100, seed mean). If it fails, it is reported as failed and the topic is re-examined
  before any Phase 2 design work; no rewording.
Also reported (not a gate): the same arms at the TGT1 budget are out of scope (TabPFN limits), so not run.

## Amendment A3b (2026-12-05, after a timing-only smoke test, before any full-size A3 number was computed)
Reason: on this CPU, TabPFN v2 predicts ~2k rows per 36 s and TabICL ~10k per 124 s; the full ~150k-row
target-test set would need ~7.5 h for 12 fits. Smoke numbers seen so far: seed 0, 17to18, first 5k test rows only
(TABPFN100 F1 0.843, TABICL100 0.866); they are timing checks and are not used for the gate.
Change: all arms in G-E' are scored on the SAME fixed random subset of 20,000 target-test rows per (seed, direction),
drawn with np.random.default_rng(seed + 500) without replacement. ORACLE, TGT100 and SSL100 (HGB and MLP) are refit with
run.py's exact settings and draws and re-scored on that subset, so every arm in G-E' sees identical test rows.
The full-test pilot numbers in results.csv stay as they are and are reported beside the subset numbers.
G-E' rule unchanged: ORACLE - max(TGT100, SSL100, TABPFN100, TABICL100) >= 8 macro-F1 points in at least one
direction (best of HGB/MLP for ORACLE/TGT100/SSL100, seed mean). Prediction is done in batches of 2,000 rows.

## Verdict for G-E' (A3/A3b), computed 2026-12-05 from results_tabfm.csv (48 fits, exit 0)
Macro-F1 x100 on the fixed 20k test subset, best of HGB/MLP where applicable, mean of seeds 0-2:
| Arm | 17->18 | 18->17 |
|---|---|---|
| ORACLE | 94.91 | 99.86 |
| TGT100 | 83.05 | 88.97 |
| SSL100 | 83.50 | 89.07 |
| TABPFN100 (v2) | 84.71 | 92.40 |
| TABICL100 (v2) | 84.84 | 92.71 |
Gap ORACLE - best arm: 17->18 = 10.06 (TabICL); 18->17 = 7.15 (TabICL).
G-E' (>= 8 in at least one direction): PASSED (17->18 only). 18->17 is below 8.
Per-seed gaps: 17->18 6.97 / 7.73 / 13.09; 18->17 8.85 / 5.54 / 6.69.
Consequence recorded now: TabICL is the strongest baseline, it narrows the gap compared with Amendment A2's G-E by 1.1 and 3.7
points, and the remaining gap is seed-sensitive. Phase 3 gates must use TabICL/TabPFN as the reference baseline.

## Approval lock (2026-12-05)
Approved by the authors: the Phase 2 design (phase2/PHASE2_DESIGN.md), gates P3-G0..P3-G6 as written in its section 8,
10 seeds at B in {50, 100} (5 seeds elsewhere), and the NetFlow-v3 size check/download. From here the Phase 3 gates
are frozen; any change is written as a dated amendment before the numbers it affects exist.

## Amendment A4 (2026-12-05): operational details of P3-G0, fixed before any NetFlow-v3 data was read
P3-G0 is defined in phase2/PHASE2_DESIGN.md section 8. Details the design left open, fixed now:
- Data: the four UQ NetFlow-v3 CSVs as downloaded from rdm.uq.edu.au (zip sizes 110,825,147 / 417,476,635 /
  72,956,946 / 780,113,687 bytes). Binary label = the dataset's own binary 'Label' column.
- Features: all numeric columns except identifiers and time stamps (IP addresses, ports, flow start/end
  milliseconds, any flow ID) and the label/attack columns; sign*log1p transform, then StandardScaler fit on the pool.
- Split: rows sorted by flow start time; earliest 60% = pool, next 10% = gap (unused), last 30% = test.
- Test scoring: every arm is scored on the same fixed random subsample of min(500,000, |test|) test flows per seed
  (rng seed + 500). If the test window holds only one class, the dataset is reported as "not scorable under the
  time-ordered split" and counts as not passing for P3-G0.
- 100 labels: 50 attack + 50 benign drawn at random from the pool (stratified, as in the pilot; this favours the
  baselines, so the gate is conservative). If the pool has fewer than 50 of a class, all of that class are used and
  the rest are filled from the other class.
- ORACLE: trained on a uniform random subsample of min(500,000, |pool|) labelled pool flows (memory cap).
- SSL100: SelfTrainingClassifier(threshold 0.95, max_iter 10), 100 labels + 20,000 unlabelled pool flows.
- TABPFN100: TabPFN v2 (tabpfn-v2-classifier-v2_default.ckpt); TABICL100: TabICL v2 (tabicl-classifier-v2-20260212.ckpt);
  both default settings, on the Kaggle T4 GPU, predicting in batches.
- Models for ORACLE/TGT100/SSL100: HistGradientBoosting(max_iter 300) and MLP(256,256; max_iter 40; early stopping;
  batch 512), best of the two per arm on the seed mean, as in the pilot.
- Seeds 0-4. Metric macro-F1 at 0.5 (primary); AUROC, PR-AUC and MCC recorded.
- Verdict: P3-G0 passes if ORACLE - max(TGT100, SSL100, TABPFN100, TABICL100) >= 8 macro-F1 points on >= 2 of the 4
  NetFlow-v3 datasets.

## P3-G0 verdict (2026-12-06): NOT PASSED

Judged by phase3/src/g0_judge.py on all six returned notebooks (phase3/results/, code b36b4d8963, Kaggle T4,
5 seeds x 8 arms per dataset, no tracebacks). Gap = ORACLE - best 100-label arm (seed-mean macro-F1, best of
HGB/MLP per arm). Rule: gap >= 8 on >= 2 of 4 datasets.

| Dataset | ORACLE | Best 100-label arm | Gap | >= 8 |
|---|---|---|---|---|
| NF-UNSW-NB15-v3 | 99.99 | TGT100 99.78 | 0.21 | no |
| NF-ToN-IoT-v3 | 90.65 | TGT100 83.74 | 6.91 | no |
| NF-BoT-IoT-v3 | 96.49 | TABPFN100 62.20 | 34.29 | yes |
| NF-CSE-CIC-IDS2018-v3 | 48.36 | SSL100 59.69 | -11.33 | no |

P3-G0: 1 of 4 datasets with gap >= 8 -> NOT PASSED. Per PHASE2_DESIGN.md section 8, Phase 3 stops here.
Observations (not part of the verdict): CIC-2018 test window holds only Benign/Bot/Infilteration, which the
oracle does not detect (recall ~0), so the oracle is below the 100-label arms; BoT-IoT test window is 99.97%
attacks, so macro-F1 there is driven by ~150 benign test flows; ToN-IoT TGT100-HGB varies 75.3-90.4 across seeds.
Any change of split, gap rule or datasets after this point is a new, dated amendment that needs authors
approval and must be reported as made after seeing these results.

## Amendment A5 (2026-12-06): gate P3-G0b, attack-family classification. POST-HOC.

Written AFTER the P3-G0 verdict above (NOT PASSED) and after seeing its numbers, including the per-family recall
columns of the binary runs. Author decision 2026-12-06: "A: attack families". It must be reported in the paper as a
post-hoc change of task made after the binary gate failed. P3-G0's verdict stays NOT PASSED and is reported too.

What changes from A4 (everything else, including data, preprocessing, the time-ordered 60/10/30 split, the 500k test
subsample with rng seed+500, ORACLE 500k, SSL100 20k unlabelled, model settings, T4, seeds 0-4, is unchanged):
1. Target = the dataset's "Attack" column (Benign plus each attack family), not the binary Label.
2. Scored families = families with >= 20 flows in the pool window AND >= 20 flows in the test window. Test flows of
   other families are left out of the macro metrics and reported separately (count and how each arm labels them).
   A dataset with fewer than 3 scored families (Benign plus 2 attacks) is "not scorable" = not passing.
3. The 100 labels are drawn uniformly at random from the pool (rng seed), with no stratification: stratifying by
   family needs the labels themselves. The same 100 rows feed TGT100, SSL100, TABPFN100 and TABICL100.
4. TabPFN v2 accepts at most 10 classes: if the 100 labels hold more than 10 families, TABPFN100 is fit on the rows of
   the 10 most frequent labelled families (ties by family name) and the number of dropped rows is logged.
5. Metrics over scored families: macro-F1 (primary), one-vs-rest macro AUROC, macro PR-AUC, multi-class MCC; plus
   recall for every family. Classes a model never saw get probability 0.
6. Gate rule unchanged in form: gap = ORACLE - best of (TGT100, SSL100, TABPFN100, TABICL100), seed-mean macro-F1,
   best of HGB/MLP per arm; P3-G0b passes if gap >= 8 on >= 2 of the 4 NetFlow-v3 datasets.
If P3-G0b fails, Phase 3 stops again and the authors decide; no further task changes without a new amendment.
7. (Added 2026-12-06 before any multi-class result existed, after the first local smoke run crashed.) HGB and MLP
   early stopping need >= 2 rows per family for their internal stratified validation split. If any family has
   fewer than 2 labelled rows in a training set, that fit uses early_stopping=False (HGB max_iter 300, MLP max_iter
   40, otherwise unchanged); the row's note column says so.
8. (Added 2026-12-06 from the local UNSW smoke slice, before any Kaggle multi-class run.) Default multi-class HGB
   does not fit its own training data here (50k-row smoke oracle: training macro-F1 0.22, AUROC 0.64), a numerical
   failure on extremely imbalanced families. With l2_regularization=1.0 and max_leaf_nodes=15 the same fit reaches
   training macro-F1 0.97. Every HGB fit in P3-G0b (ORACLE, TGT100, SSL100) uses these two settings; nothing else
   was tried or tuned.

## P3-G0b verdict (2026-12-06): NOT PASSED

Judged by phase3/src/g0b_judge.py on phase3/resultsb (all runs Tesla T4, no tracebacks).

| Dataset | Result |
|---|---|
| NF-UNSW-NB15-v3 | 10 scored families; ORACLE 54.71, best 100-label arm TABICL100 17.23, gap 37.48 (>= 8) |
| NF-ToN-IoT-v3 | NOT SCORABLE: scored families ['Benign', 'ddos'] |
| NF-BoT-IoT-v3 | NOT SCORABLE: scored families ['Benign', 'DDoS'] |
| NF-CSE-CIC-IDS2018-v3 | NOT SCORABLE: scored families ['Benign'] |

1 of 4 datasets with gap >= 8; the gate needs 2. Not-scorable counts as not passing (A5 item 2).
Scorability is decided from the full time-ordered split before any seed runs, so ToN-IoT seeds 0-2
Update 2026-12-06: ton-a pulled (T4, no traceback): NOT SCORABLE, scored ['Benign', 'ddos'], as expected. All 6 notebooks in.
Cause: on ToN, BoT and CIC18 the attack families present in the pool window and in the test window are almost
disjoint (e.g. ToN pool: dos, injection, scanning; test: Backdoor, mitm, password, ransomware, xss).
Per A5, Phase 3 stops; the authors decide. No further task change without a new amendment.

## Replacement-dataset scorability check (2026-12-06, after the P3-G0b verdict; CPU only, no model trained)

The authors downloaded CIDDS-001 (hs-coburg.de, 402,679,606 B) and LITNET-2020 ALLinONE.zip (GitHub LFS,
1,229,455,926 B, sha256 443ddfa4... matches the LFS oid) and checked them with the A5 rule (time-sorted 60/10/30
split; a family is scored if it has >= 20 flows in the pool and >= 20 in the test window; need >= 3).
- CIDDS-001 OpenStack (31,287,933 flows): NOT SCORABLE, scored ['normal']. Every internal attack was run 14-28 Mar;
  the test window starts 7 Apr.
- CIDDS-001 ExternalServer (671,241 flows): scored normal, portScan (pool 15,765 / test 952), bruteForce
  (1,768 / 280), plus 'suspicious' and 'unknown', which are unlabelled internet traffic, not attack families.
  This meets the >= 3 minimum only with exactly normal + 2 attacks.
- LITNET-2020 (39,603,674 flows, Mar 2019 - Jan 2020): NOT SCORABLE, scored ['normal']. Each of the 12 attack
  types occurs in a single burst (e.g. udp_f only Mar 2019, tcp_syn_f only Dec 2019, tcp_red_w/icmp only Jan 2020).

## Amendment A6 (2026-12-06): gate P3-G0c, per-family chronological split. POST-HOC.

Written AFTER the P3-G0 and P3-G0b verdicts (both NOT PASSED) and after the replacement-dataset check above.
Author decision 2026-12-06: "write Amendment A6 with the per-family chronological split". It must be reported in the
paper as a second post-hoc change, together with both earlier verdicts, which stay NOT PASSED.

Reason: public flow datasets record each attack family in its own campaign, so one global time cut leaves almost no
family on both sides (6 of 7 checked datasets have <= 3 scored families).

What changes from A5 (everything else in A5, items 1-8, is unchanged):
1. Split: for each family f (value of the Attack column, Benign included) separately, sort f's flows by flow start
   time (stable); the earliest floor(0.6*n_f) go to the pool, the next ones up to floor(0.7*n_f) are a gap and are
   never used, the rest go to the test window. The pool and test sets are the union over families.
   Within every family, every test flow starts no earlier than every pool flow of that family. Across families
   this does not hold; the paper states this, and the count below reports how much the time ranges overlap.
2. Scored families: as A5 item 2 (>= 20 pool flows and >= 20 test flows), which under this split means n_f >= 67.
   Need >= 3 scored families (Benign plus 2 attacks), otherwise "not scorable" = not passing.
3. Datasets in the gate: the same 4 NetFlow-v3 datasets (UNSW, ToN, BoT, CIC18). CIDDS-001 and LITNET-2020 have
   other feature sets and are NOT part of P3-G0c; they appear only in the CPU count below.
4. Test subsample (500k, rng seed+500), ORACLE 500k, the 100 uniform labels, SSL 20k unlabelled, the scaler fit on
   1M pool rows: drawn from the new pool/test exactly as in A5.
5. Gate P3-G0c: gap = ORACLE - best of (TGT100, SSL100, TABPFN100, TABICL100), seed-mean macro-F1 over seeds 0-4,
   best of HGB/MLP per arm; passes if gap >= 8 on >= 2 of the 4 datasets. All 4 are re-run, UNSW included (its
   P3-G0b number used the global split and does not count for P3-G0c).
If P3-G0c fails, FLOWSEED Phase 3 stops; no further split or task change.
6. Before any model is run under A6, a CPU-only count of scored families under this split is done on all 7 data
   sources (4 NetFlow-v3, CIDDS-001 internal and external, LITNET-2020). It trains nothing and is recorded below.

### A6 item 6 count (2026-12-06, CPU only, phase3/src/a6_count.py -> phase3/a6_count.txt)

| Source | Flows | Scored families | Scorable | Test flows earlier than latest pool flow |
|---|---|---|---|---|
| NF-UNSW-NB15-v3 | 2,365,424 | 10 | yes | 27.2% |
| NF-ToN-IoT-v3 | 27,520,260 | 10 | yes | 94.3% |
| NF-BoT-IoT-v3 | 16,933,808 | 5 | yes | 100.0% |
| NF-CSE-CIC-IDS2018-v3 | 20,115,529 | 15 | yes | 90.6% |
| CIDDS-001 OpenStack | 31,287,933 | 5 | yes | 10.3% |
| CIDDS-001 ExternalServer | 671,241 | 3 (suspicious/unknown excluded) | yes | 8.3% |
| LITNET-2020 | 39,603,674 | 13 | yes | 71.1% |

All 4 gate datasets are scorable under A6. The last column is the cross-family time overlap named in A6 item 1: on
ToN, BoT and CIC18 most test flows start before some pool flow of another family, so the split is chronological only
within each family. Nothing was trained; no gap is known yet.

## P3-G0c verdict (2026-12-07): PASSED

Judged by phase3/src/g0c_judge.py on phase3/resultsc (all 6 notebooks: Tesla T4, kit code a815f0f02a, no tracebacks,
all seeds 0-4 present). Seed-mean macro-F1, best of HGB/MLP per arm:

| Dataset | Scored families | ORACLE | Best 100-label arm | Gap |
|---|---|---|---|---|
| NF-UNSW-NB15-v3 | 10 | 57.52 | TABPFN100 23.31 | 34.21 |
| NF-ToN-IoT-v3 | 10 | 72.59 | TABICL100 40.22 | 32.38 |
| NF-BoT-IoT-v3 | 5 | 55.97 | TABICL100 41.09 | 14.89 |
| NF-CSE-CIC-IDS2018-v3 | 15 | 65.57 | TABPFN100 33.73 | 31.84 |

4 of 4 datasets with gap >= 8 (rule needs 2). Smallest single-seed gap: 14.57 (BoT seed 2).
Peak RAM per notebook 3.2-11.8 GB. Reported together with P3-G0 and P3-G0b (both NOT PASSED) and Amendments A5/A6.

## Amendment A7 (2026-12-07): Round 2 operational details, fixed before any FLOWSEED or selection-baseline number

Written after P3-G0c PASSED and before any method run. Round 2 runs under A5 (attack-family task, scored families,
uniform labels for learners, TabPFN 10-class rule, metrics, A5 items 7-8) and A6 (per-family chronological split).
Code: phase3/src/r2_run.py. Gates P3-G1..P3-G6 keep their pass conditions from phase2/PHASE2_DESIGN.md section 8.

1. Scope of Round 2 (this round): the 4 NetFlow-v3 datasets, budgets B in {50, 100}, seeds 0-9, backbones HGB and MLP.
   Arms: FLOWSEED; selection baselines RANDOM, MARGIN, KCENTER, TYPICLUST, PROBCOVER, MAXHERDING, each with the same
   encoder, propagation (S6) and backbone (S7) as FLOWSEED, so only the selection rule differs; learners TGT, SSL,
   LS (label spreading), TABPFN, TABICL on uniform random labels; ORACLE once per seed.
   Deferred to a later round, with its own amendment before it runs: Tab-AICL and TANN/EPIC (licence check first),
   FT-Transformer, budgets 20/200/500, ablations, label noise, the scaling study (P3-G4), CIC-IDS2017/2018.
   P3-G2 and P3-G3 are judged only after those baselines are in; Round 2 numbers are reported as interim.
2. Local scale (design S3): "k flows' worth of weight" gives rho_j = 0 whenever a cluster holds > k flows, which is
   the normal case at n/m = 10^2-10^3 flows per cluster. The unit is therefore centroids: rho_j = distance from mu_j
   to its k-th nearest other centroid, k = 32. Still density-adaptive, since k-means places more centroids where
   flows are dense. Label-free geometry probe on the UNSW pool (rank-Gauss + random 32-d projection, no labels): the flow-level
   32-NN distance is 0.026 while the median cluster radius q is 0.144 (m = 2^14), so with k in flows no ball is
   certifiable; with k = 32 centroids, median rho = 0.49 and greedy certified coverage is 0.18 at B=50, 0.28 at B=100.
3. Ball radius of any anchor a (FLOWSEED or baseline) = c * rho of a's cluster in the final assignment pass, c = 1.
4. S4 greedy uses the certified cover A[j,j'] = d(mu_j, mu_j') <= c rho_j' - q_j - q_j'. When no candidate has
   certified gain > 0, the pick falls back to the heaviest uncovered, not yet chosen cluster; the number of
   fallbacks is logged in the note column.
5. S7 pseudo-labels: class-balanced, at most 200,000 in total (equal cap per propagated class), drawn without
   replacement with probability proportional to max(0.05, 1 - d/r) (d = distance to the nearest covering anchor,
   r = its radius); the B true labels are always included. Weighting is done by this sampling, not by sample_weight,
   so HGB and MLP are trained the same way.
6. Test prediction: flows covered by consistent anchors get the anchor label; scores for AUROC/PR-AUC are
   0.5*one-hot + 0.5*backbone probabilities on those flows (argmax = anchor label), backbone probabilities elsewhere.
7. P3-G1 checks, on a fixed uniform sample S of 20,000 pool flows per seed: eps_S = share of S covered by SOME pool
   flow's ball with a different family (exact over the whole pool); Theorem 1 holds iff err_S(h) <= eps_S +
   (1 - cov_S + eps_S) * e_g with e_g the backbone error on abstained S flows; Theorem 3 holds iff FLOWSEED's
   certified (centroid-level) coverage <= its exact pool coverage. Any violation is a bug (design gate P3-G1).
8. Encoder (S1): rank-Gauss (QuantileTransformer to normal, fit on 1M pool flows) -> MLP p-256-256-32, projection
   head 32-64-32, InfoNCE temperature 1.0, 30% corruption from other rows' values, batch 4096, Adam 1e-3, 2,000
   steps, mixed precision on GPU. k-means: m = 2^14, Lloyd 20 iterations on 1M uniform pool flows, then a full pass.
9. Baseline settings fixed now: KCENTER greedy farthest-first on the whole pool from one random start; TYPICLUST
   k-means K=B, most typical member per cluster (1 / mean distance to 20 NN among <= 20k sampled members);
   PROBCOVER and MAXHERDING on a uniform 100,000-flow pool subsample (pool-wide graphs are quadratic), ProbCover
   delta = 5th percentile of the distance to the nearest point of another k-means (K=B) cluster (= 95% purity rule),
   MaxHerding Gaussian kernel with sigma = median 32-NN distance; MARGIN 10 random warm-start labels then 5 equal
   rounds of lowest top-2 margin of HGB over the same subsample (its labels count toward B).
10. Test subsample, ORACLE, SSL settings and seeds' test draws as in A5. Learner labels: the first B of one uniform
    pool permutation per seed (so B=50 is nested in B=100).
11. Label spreading (sklearn LabelSpreading, knn kernel, 7 neighbours, 30 iterations, on the B labels + the same
    20,000 unlabelled flows as SSL): test flows with no labelled neighbour get uniform probabilities over the
    labelled families. Smoke runs (UNSW, 2M rows, 100 encoder steps, m = 2^10) checked that every arm runs; their
    numbers are not used for anything.

### P3-G2 / P3-G3 verdicts (2026-12-08, from Round 2)
Deferred baselines can only raise the strongest-arm score, so both outcomes are fixed by Round 2 and are judged now.
- P3-G2 (B=100, close >=50% of gap on >=3 of 4 with Holm p<0.01): FLOWSEED closes -15% (UNSW), -21% (ToN), -5% (BoT), -8% (CIC18). **P3-G2: NOT PASSED.** Branch taken as written: the paper becomes a benchmark study (author decision 2026-12-08).
- P3-G3 (adaptive-radius selection >=2 macro-F1 better than the best of ProbCover/MaxHerding/TypiClust on >=3 datasets, same encoder and propagation): FLOWSEED is below the best coverage method on 8 of 8 cells (-0.75 to -5.57). **P3-G3: NOT PASSED.**

## Amendment A8: benchmark study (written 2026-12-08, before any Round 3 run)
1. Framing. The paper becomes a benchmark of label-scarce attack-family classification on NetFlow-v3 under the A6 per-family chronological split. FLOWSEED stays in as one arm (certified-cover selection); its theorems stay as checked statements (P3-G1, 0 violations), with no superiority claim.
2. Research questions. RQ1: which label-selection rule works best at small budgets? RQ2: does label propagation + pseudo-labelling help over training the backbone on the labelled flows alone? RQ3: do tabular foundation models (TabPFN, TabICL) beat selection + a classic backbone? RQ4: how do the answers change from 20 to 500 labels? RQ5: how much does a random (iid) split overstate scores compared with the A6 split?
3. Round 3 arms. (a) "<RULE>-PLAIN": each of the 7 selection rules with the backbone trained on the B selected flows only (no propagation, no pseudo-labels), HGB and MLP. (b) every Round 2 arm unchanged. Round 2 rows are reused as they are; Round 3 does not rerun them.
4. Budgets. Seeds 0-9 at B=50/100 for the -PLAIN arms. Seeds 0-4 at B=20/200/500 for all arms (Round 2 arms and -PLAIN). Budget-curve claims use 5 seeds and say so.
5. Split check (RQ5). Seeds 0-2, B=50/100, a random 60/40 split of all flows (same 500k test cap): ORACLE, TGT, RANDOM-PLAIN, TYPICLUST, FLOWSEED. Scored families as in A6 (>=20 pool and test).
6. Selections in Round 3 are recomputed (GPU encoder training is not bit-reproducible); -PLAIN rows are compared with Round 2 rows of the same seed only through seed means.
7. Statistics. Per cell: seed mean +- sd of the best backbone; all-pairs one-sided Wilcoxon against the best arm with Holm correction; average rank over the 4 datasets x budgets (Friedman + Nemenyi critical difference).
8. Dropped from A7's deferred list, with reasons: Tab-AICL and TANN/EPIC (would need reimplementation and a licence check; the coverage family is already represented by 3 rules), FT-Transformer (two backbones + two foundation models already), label-noise test and FLOWSEED ablations (FLOWSEED is no longer the contribution), scaling study P3-G4 (Round 2 timings are reported as measured; no near-linear claim), CIC-IDS2017/2018 (the CIC18 NetFlow-v3 version is already in).
9. No further rounds after Round 3 unless a run fails; a failed notebook is rerun unchanged.

## Amendment A9: ProbCover radius per budget (written 2026-12-09, before any fix run)
1. Defect. A7 item 9 sets ProbCover's delta from k-means with K=B. The runners computed ProbCover once at the largest budget of the notebook and took B-prefixes, so delta came from K=Bmax: K=100 for Round 2 at B=50 (seeds 0-9) and Round 3 plain seeds at B=50 (seeds 5-9); K=500 for Round 3 curve seeds at B=20/50/100/200. B=100 rows of Round 2 / plain seeds and all B=500 rows used K=B and are correct.
2. Fix. src/r3_run.py now runs ProbCover separately at each budget with K=B (like TypiClust). No other rule changes: the B-prefix of FLOWSEED, RANDOM, KCENTER and MAXHERDING does not depend on Bmax.
3. Rerun (ProbCover rows only, file r3pc_results.csv). Seeds already run with the old code: PROBCOVER at B=20/50/200 and PROBCOVER-PLAIN at B=20/50/100/200 ("pc-curve" seeds); PROBCOVER and PROBCOVER-PLAIN at B=50 for all other seeds 0-9 ("pc-b50" seeds). unsw-b and bot-b (curve seeds 2,3) run with the fixed code, so for them only B=50 full PROBCOVER is redone.
4. Superseded rows are replaced, not averaged: the report loads A9 rows first and they win on (split, seed, budget, method, model).
5. Selections are recomputed with a retrained encoder (A8 item 6 applies).

### Round 3 complete (2026-12-10)
unsw-b (P6) 5.57 h and bot-b (P6) 6.03 h wall clock, T4, DONE, no traceback, 266 rows each; ProbCover rows all K=B (A9 code).
19 of 19 notebooks in; P3-G1 on 2056 rows: Theorem 1 and Theorem 3 violations 0. unsw-b ProbCover delta is 0 at B=200 and 500
for both seeds (same duplicate-flow cause as the A9 batch note: the 5th-percentile rule itself returns 0); reported as measured.
With all 10 seeds the -PLAIN arms now have every seed at B=50/100, so the pre-written rank rule (arms with all seeds in every
B=50/100 cell) includes them. Average rank: TYPICLUST 4.12, TYPICLUST-PLAIN 5.75, PROBCOVER-PLAIN 6.12, MAXHERDING-PLAIN 6.25,
PROBCOVER 6.75, FLOWSEED 7.00, TABICL 7.62 (18 arms, Friedman p = 6.59e-08). FLOWSEED is best in 1 of 20 cells (UNSW B=20),
behind the best arm with Holm p < 0.05 in 1 (UNSW B=100), and not separable from the best in the other 18. At B=20/200/500 there
are 5 seeds, where a one-sided Wilcoxon cannot reach p < 0.05 after Holm, so those ties reflect n=5, not equivalence.
