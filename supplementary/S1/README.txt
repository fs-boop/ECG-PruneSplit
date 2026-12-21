Joint pruning and partitioning for edge–cloud ECG inference under uplink constraints
Supplementary Data S1. Aggregate results and numerical checks

Run
From this directory, keep tables/ next to verify_results.py and run
    python verify_results.py
Python 3.9 or later is sufficient. The script uses only the standard library.
It reads local CSV files, prints comparisons and raises an error on a failed check.

Scope
These files support the numerical comparisons from the supplied summaries.
They contain no ECG waveforms, patient identifiers, individual predictions, model
weights, raw meter traces or hardware credentials. The script does not retrain a
network, rerun a device, recalibrate a power meter or regenerate patient bootstrap
intervals from individual data. Patient-level resampling and training require
additional inputs. PTB-XL v1.0.3 is available via DOI 10.13026/kfzx-aw45.
The class mapping and use of validation fold 9 are described in Section 5.1.

Groups and units
A runs the original network locally. B starts from the globally pruned model,
prunes at each split and selects a feasible pair. C applies the branch search to
the original model. D partitions the globally pruned model without more pruning.
EI and CI denote full edge and full server inference. In the fixed-cap sweep,
Original-CECI sends raw features. In dynamic replay, ORIG_CECI and PROP_CECI
use the same Block08 boundary and ECF2 with level-6 zlib compression.
Input energy refers only to the Raspberry Pi USB-C measurement. Total energy
includes idle time. Incremental energy subtracts the paired idle baseline.
Times use ms unless labelled s. Power uses W and energy uses J. One kB is
1,000 bytes. One KiB is 1,024 bytes. Uplink caps use decimal Mbit/s. A change
in two percentages is reported in percentage points (pp). Ratios use values
before rounding. A per-column median need not preserve a row-wise identity.

File guide
  validation.csv and correct.csv
    Four selected configurations. Percentages and correct counts for the four
    validation groups, with denominators 156, 137, 215 and 1,577. The last group
    contains residual SR records, some of which have other abnormalities.
  matched_intervals.csv
    Fig. 3a. Patient-paired differences for B versus D at a common boundary,
    using 2,000 draws. AF denotes AF-AFL. Point differences are in pp.
  exploratory_intervals.csv
    Section 6.5.1. Separate 10,000-draw patient bootstrap for B (percent) and
    B minus A (pp). The resampling seed was 20261220. The validation records
    also informed selection. The intervals are conditional on the models.
  boundaries.csv
    Fig. 1. Reference partition counts, tensor sizes and ECF2 frame summaries.
  attempts.csv
    Section 6.3. Each row represents one candidate attempt, including retries.
    step_budget, actual_deleted_channels and remaining_root_channels describe
    the proposed change, including rejected attempts. Rejection restores the
    parent width before the next attempt. Recorded first-attempt budgets are
    checked against Section 4.4. This is a description of the observed trials.
    Accuracy uses percent and macro_recall_val is a fraction. The script checks
    retrospective eligibility. Agreement does not identify the historical rule.
  s03.csv and scenarios.csv
    Table 3 and Fig. 4. S03 is the median frame case at 137.5 kB/s and a 5-fold
    edge multiplier. Group columns in scenarios.csv are predicted times in ms.
    For each rate and edge multiplier, stat varies the frame statistic for B
    and C. D uses the same median-frame reference in the three panels. A is
    independent of the upload rate and frame statistic. The 27 rows are
    scenarios, not independent trials. The B versus D reductions in Fig. 4
    are relative to that reference. Only the median panel matches the frame
    statistic across all three transmitting groups.
  profiles.csv and sweep.csv
    Sections 6.5.1 and 6.5.3. Profiles cover the 236 eligible B candidates, with
    accuracy and recall on [0,1], median bytes and reference times in ms. For a
    rate in kB/s the upload time in ms is bytes divided by rate. The script
    recomputes both minima at all 247 settings, then tightens the recall cutoff
    to 83% in S03. No additional hardware observation is implied by that check.
  architectures.csv
    Fig. 8. Architecture-specific B versus D comparisons. Encoded sizes use KiB
    and predicted latency excludes coding time. Each architecture used one seed.
  fixed_count.csv
    Table 5. Four runs per strategy at 1 Mbit/s, 200 requests per run. The
    block_id is a run label, not a network boundary. For the observed rates,
    effective_uplink_mbps is the calibrated uplink value.
  fixed_latency.csv
    Table 6. Four run-level P50 and P95 values for each cap (bw) and mode.
    The 1 Mbit/s EI and Proposed entries reuse the corresponding A and B runs.
  fixed_energy.csv
    Section 6.7.2. Three separate 300 s runs per mode and cap (bandwidth).
    Interarrival times were 6, 2 and 1.5 s for 0.5, 2 and 10 Mbit/s, respectively.
  dynamic.csv
    Table 7. Three 300 s runs per mode at 58 scheduled requests per run.
    P50 and P95 include late completions. Energy stops at 300 s. The bytes
    column gives the run median and late counts replies after the window.
    The raw_idle_w column gives the mean during the preceding 60 s.
