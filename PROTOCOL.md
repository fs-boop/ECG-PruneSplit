# Reproduction protocol

## What the archive supports

The proposed method is group B, starting from the globally pruned Step1 network. The 17 unmodified roots are profiled within B. They do not reproduce the separately profiled group D comparator. The reference archive combines the frozen EXP03 Q82 feedback run with the codec-aware EXP05 V0.7 candidate costs carried into V0.7a. It covers the proposed method on the validation fold. It omits comparison methods, hardware deployment traces, power measurements, per-record predictions and raw ECGs.

| File under `reference/` | Source and role |
|---|---|
| `attempts.csv` | EXP03 pruning history, one row per attempted update. Costs are predicted generation times in ms. |
| `branches.csv` | EXP03 stop conditions and training counts for each independent cut. |
| `step1_profile.json` | Measured batch-one CPU profile used to scale operation counts during generation. |
| `candidates.csv` | V0.7 candidate costs, collapsed across scenarios to a single row per model and cut. Includes 17 unmodified roots and 226 attempts. Seven failed attempts remain visible for auditing. |
| `expected.csv` | V0.7a archived winners for checking the 27 scenarios. The search never reads these answers to choose a model. |
| `weights/` | Step1 iteration 13 and the two unique winners. Only network configuration, model state, format identifiers and model ID are retained. |
| `SHA256SUMS` | Digests for the exported reference files. Run `sha256sum -c reference/SHA256SUMS` from the project root. |

The two source CSVs were `v07_candidate_costs.csv` (SHA-256 `65ef7c6fa6928195fdf0be5a8818191a4461021b410d94f9fd31cc3ca6868280`) and `selection_by_scenario.csv` (SHA-256 `3dfb49e4623e51ae3df63506b56d5557db5babec5b00a2197638f4548dfac991`). Row-level clinical data, local paths and individual identifiers are excluded.

## Cohort and training

1. Read the 500 Hz, 10 s, 12-lead records from PTB-XL 1.0.3 in metadata order. The source metadata SHA-256 is `7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b`.
2. Assign the first matching SCP code group below, including a present code with confidence zero. Exclude 950 unmatched records. These are task-specific class names. In particular, SR alone does not establish clinical normality.
3. Use folds 1–8 for training (16,684), fold 9 for validation (2,085) and keep fold 10 (2,080) outside this analysis. Verify that both patient and record sets are disjoint. Estimate each lead's population mean and standard deviation using training records only. The cache includes all three splits. The training, ranking and selection scripts in this repository do not read fold 10 signals. Fold 10 had been accessed in earlier experiments. It cannot support an independent test claim here. Fold 9 informed model selection and the reported validation scores.
4. Train ResNet1D-34 with widths 64/128/256/512, 3/4/6/3 residual blocks, a 512-unit hidden layer and dropout 0.1. Use seed 42, batch size 32, cross-entropy and AdamW with learning rate 0.001 and weight decay 0.0001. Keep the first highest validation accuracy over 50 epochs.
5. Global Taylor pruning uses normalized activation–gradient scores and preserves residual channel identities. Delete up to one sixteenth of the initial number of channels per round, retain at least 20% globally and at least one channel per group. Fine-tune for two epochs at 0.0001. Keep the last model strictly above the original validation accuracy minus two percentage points, for at most 16 rounds.

| Priority | Paper label | SCP codes |
|---:|---|---|
| 0 | AF-AFL | AFIB, AFLT |
| 1 | PXC | PAC, PVC, BIGU, TRIGU, PRC(S) |
| 2 | Other | SBRAD, STACH, SARRH, SVTAC, PSVT, SVARR |
| 3 | SR | SR |

For compatibility with prepared caches, the stored class names remain AF, PXC, Sinus and Normal, in that order. They map to the four paper labels above. “Other” covers the listed rhythms. The last class denotes residual SR after priority assignment and does not imply a clinically normal ECG.

## Feedback and selection

Each cut (Stem and Block01–Block16) starts from the same Step1 weights. An action deletes one output channel and the identity-linked successors sharing its original ID, stopping at a projection, a missing ID or the last surviving channel.

For each sample, sum activation times the gradient of its cross-entropy over the group and time, then take the absolute value. L2-normalize global and class-conditional means separately across candidate groups. With these normalized vectors, risk is `0.2 G + 0.8 (0.5 mean(C) + 0.5 max(C))`. Greedily maximize `max(0, ΔTgen) / (risk + 1e-12)`. Recompute the marginal cost after each removal and refresh the risk after an accepted round.

- Generation uses an operation-scaled CPU profile, **raw feature bytes**, 137,500 B/s and γ = 5. Start with a budget of ceil(initial width / 16). Try the full, half and quarter budgets, rounded up, clipped to leave at least 1% of the initial width and deduplicated.
- **Generation (H).** Fine-tune each candidate for two epochs. The portable implementation requires a strict generation-cost decrease, accuracy **> 0.8904556354916068** and macro recall **≥ 0.82**. The fixed accuracy cutoff is four percentage points below the archived original accuracy. The historical cutoff was documented for Block01 and Block08. Agreement with the other recorded decisions does not establish the exact historical cutoff for every branch. A failed attempt leaves the parent unchanged. Stop when all fallbacks fail, after three consecutive accepted improvements below 0.5%, or at 16 attempts, 32 epochs or the width limit.
- Final selection uses a lossless ECF2 frame (zlib level 6, float32, one record per frame). Let B be the median, mean or 95th percentile of frame bytes including application headers. For R in B/s the archived V0.7a model uses **T(ms) = γ × (prefix + encode) + 1000 × B / R + decode + suffix**. The table columns `t_pre_ref_ms`, `t_enc_ref_ms`, `t_dec_ref_ms` and `t_post_ref_ms` provide these reference components. Link-layer overhead and queuing are excluded.
- **Deployment (Q).** Require validation accuracy **≥ 0.90** and macro recall **≥ 0.82**. Both inputs to `deployment_eligible` are fractions. Minimize time within each cut, then across cuts. Within 1e−9 ms of the minimum, prefer fewer frame bytes, then fewer prefix MACs, then lexicographically smaller model ID. Check against direct enumeration. The grid crosses rates 137,500, 731,250 and 2,360,000 B/s with γ = 1, 3, 5 and the three frame statistics.

## Checking the thresholds

The retrospective audit requires accuracy **> 0.90**, macro recall **≥ 0.82** and a decrease in generation cost. This is a check on stored decisions. It does not control training or deployment. With 2,085 validation records, both >90% and ≥90% require at least 1,877 correct predictions. The distinction matters on other datasets.

The 243 group B rows consist of 17 starting configurations and 226 attempted updates. Of these updates, 219 were accepted and seven were rolled back. All seven fell below the recall floor. Generation and deployment metric screens therefore give the same 236 eligible IDs in this archive. New runs may differ. The separate global pruning stage in `train.py` uses its own two-percentage-point budget.

## Reproducibility boundary

The release was checked on Linux CPU with Python 3.9.19, NumPy 1.26.4, PyTorch 2.5.0 and WFDB 4.1.2. The archived baseline was trained with Python 3.8.6 and PyTorch 1.12.1. The portable runner retains the method and budgets, drops cluster scheduling and resume logic, and measures local CPU component medians for new candidates. Different kernels, timing environments and training runs can change scores, frame sizes and winners. Fixed replay uses the supplied costs. Re-evaluation checks model metrics and exact feature recovery, independently of local timing.
