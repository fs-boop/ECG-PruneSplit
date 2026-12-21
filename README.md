# ECG-PruneSplit

Feedback-guided channel pruning and split selection for edge–cloud ECG inference. The reference implementation uses ResNet1D-34, 12-lead PTB-XL records at 500 Hz and 17 possible split points.

[中文说明](README.zh-CN.md) · [Protocol and evidence](PROTOCOL.md) · [Citation](CITATION.cff)

## What can be reproduced?

| Question | Entry point | Evidence |
|---|---|---|
| Which channels can be removed together, and at what cost? | [Scoring](ecg/importance.py) and [allocation](ecg/allocation.py) | Class-aware Taylor scores, residual dependencies and predicted time saved per removal |
| How are candidates generated and selected? | [Feedback](feedback.py) and [replay](replay.py) | 17 independent branches, recorded decisions and 27 offline selections for group B |
| Do the stored models preserve split inference? | [Evaluation](evaluate.py) | Three checkpoints, whole versus split logits and lossless feature transport |

Generation requires a strict cost improvement, accuracy above 89.04556% (rounded here) and macro recall of at least 82%. **Final selection requires accuracy ≥90% and macro recall ≥82%.** The two screens yield the same 236 eligible IDs on the archived data. See the [protocol](PROTOCOL.md#checking-the-thresholds) for exact bounds and the separate retrospective check.

## Reproduce the selection in one command

Run from the repository root with Python 3.9 or later. This path uses only the standard library and the included aggregate validation results.

```bash
python replay.py --verify
```

The check reconstructs the budgets, accept/reject decisions and stopping conditions of **226 attempts** across **17 branches**. It then recomputes all **27 scenarios** using 236 eligible configurations from 243 candidate rows, checks each two-level result against exhaustive search and compares it with the archived winner and predicted time. Expected totals are 219 accepted attempts, 7 rollbacks and 27/27 matching scenarios.

To inspect one operating point, change the upload rate in bytes/s, the edge time multiplier or the application-frame statistic.

```bash
python replay.py --rate 137500 --gamma 5 --stat median --branches
python replay.py --rate 731250 --gamma 5 --stat median
```

| Scenario | Selected model | Median frame | Predicted latency | Validation accuracy | Macro recall |
|---|---|---:|---:|---:|---:|
| 137,500 B/s, γ = 5 | B_Block08_D13_R0_A13 | 758 B | 32.925351 ms | 90.6475% | 82.2428% |
| 731,250 B/s, γ = 5 | B_Block01_D12_R0_A12 | 4,188 B | 16.872548 ms | 92.6139% | 85.0200% |

Predictions use archived reference timings and ECF2 frame sizes. The 17 starting profiles belong to group B. The separate comparator measurements, device latency and energy are outside this replay. Fold 9 was used for selection and evaluation. No independent test performance is claimed.

## Check the numerical comparisons

[Supplementary Data S1](supplementary/S1/) contains 15 aggregate tables, including comparator results and run-level Raspberry Pi measurements. From the repository root, run the following command with Python 3.9 or later. No additional packages are needed.

~~~bash
python supplementary/S1/verify_results.py
~~~

At 1 Mbit/s, energy per successful request fell by 54.95% for B relative to D. In a separate 300 s replay using the same split and codec for both models, total Pi input energy fell by 3.25%. The script checks the summaries. It cannot repeat device measurements or infer monitor battery life.

## Run the models

With GNU Make, run `make check` after installation to run replay, unit tests and synthetic inference together. The repository includes only three model checkpoints, approximately 7 MiB in total. The CPU example uses a synthetic input to check whole-model versus split logits and byte-exact ECF2 transport. It produces no diagnostic score.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest discover -s tests -v
```

For validation, obtain [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) separately. Set the source path to the directory containing `ptbxl_database.csv` and the extracted `records500/` tree. Allow about 5 GB for the new cache in addition to the original files.

```bash
python -m pip install -r requirements-data.txt
python prepare.py --source-root /path/to/ptb-xl-1.0.3 --output data
python evaluate.py --data data
```

The script checks all 2,085 validation records for each model and compares three metrics with the archive. The reference values are fractions.

| Checkpoint | Parameters | Accuracy | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Step1 | 620,336 | 0.924700 | 0.840681 | 0.845169 |
| Block01, decision 12 | 599,635 | 0.926139 | 0.850200 | 0.846278 |
| Block08, decision 13 | 513,999 | 0.906475 | 0.822428 | 0.811397 |

## Generate new candidates

Start from the included Step1 weights and run one independent branch. The default device is CPU. Full training and ranking are computationally intensive. A CUDA-enabled PyTorch build and a compatible driver are required for `--device cuda`.

```bash
python feedback.py --data data --cuts Block08 --out runs/block08
python replay.py --candidates runs/block08/candidates.csv --branches
```

Omit `--cuts` to cover all 17 branches. To retrain the original model, perform global pruning and then run the complete feedback pipeline on your hardware, use fresh output directories.

```bash
python train.py --data data --device cuda --out runs/train
python feedback.py --data data --device cuda --step1 runs/train/Step1.pt --out runs/all
python replay.py --candidates runs/all/candidates.csv --branches
```

The feedback run saves a candidate CSV, per-attempt decisions, weights and the CPU profile. New training and local timing can change the selected model. Only the archived inputs are used for the fixed-grid verification.

## Data and citation

The repository contains code, aggregate results and model weights. Obtain ECGs and metadata directly from PhysioNet. Use the software citation in [CITATION.cff](CITATION.cff) and cite the dataset separately.

Wagner P, Strodthoff N, Bousseljot R-D, Samek W, Schaeffter T. *PTB-XL, a large publicly available electrocardiography dataset*, version 1.0.3. PhysioNet (2022). [doi:10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45). The source dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This research software has no clinical diagnostic indication.
