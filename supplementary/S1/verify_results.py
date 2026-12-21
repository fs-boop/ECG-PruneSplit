"""Recalculate the principal comparisons using only the Python standard library."""
from collections import Counter
import csv
from math import ceil
from pathlib import Path
from statistics import median, mean

DATA = Path(__file__).resolve().parent / "tables"

def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def check(flag, label):
    if not flag:
        raise ValueError("Check failed: " + label)

def near(value, expected, tolerance=0.005001):
    check(abs(value - expected) < tolerance, f"{value} versus {expected}")

def med(records, keys):
    return [median(float(r[k]) for r in records) for k in keys]

def reduction(value, reference):
    return 100 * (1 - value / reference)

def classification():
    labels = {"AF-AFL": 156, "PXC": 137, "Other": 215, "SR": 1577}
    check(sum(labels.values()) == 2085, "validation size")
    perf = {x["group"]: x for x in rows("validation")}
    for r in rows("correct"):
        est = perf[r["group"]]
        recalls = [100 * int(r[c]) / labels[c] for c in labels]
        for c, value in zip(labels, recalls):
            near(value, float(est[c]), 1e-6)
        near(mean(recalls), float(est["Macro-Recall"]), 1e-6)
        acc = 100 * sum(int(r[c]) for c in labels) / sum(labels.values())
        near(acc, float(est["Accuracy"]), 1e-6)
        print(f"{r['group']}: accuracy {acc:.2f}%, macro-recall {mean(recalls):.2f}%, PXC {recalls[1]:.2f}%")
    for r in rows("matched_intervals"):
        near(float(r["B value (%)"]) - float(r["D value (%)"]), float(r["B-D difference (pp)"]), 1e-6)
        check(int(r["Valid bootstrap replicates"]) == 2000, "matched resamples")
    for r in rows("exploratory_intervals"):
        k = r["metric"]
        here = float(perf["B"][k])
        if r["comparison"] == "B-A":
            here -= float(perf["A"][k])
        near(here, float(r["estimate_pct_or_pp"]), 1e-6)
    print("Interval point estimates checked. Endpoints require the original patient-level predictions.")

def archive():
    boundaries = rows("boundaries")
    check(len(boundaries) == 17, "boundary count")
    for r in boundaries:
        check(int(r["prefix_macs"]) + int(r["suffix_macs"]) == 185815297, "MAC sum")
        check(int(r["roundtrip_failure_count"]) == 0, "round-trip failures")
    attempts = rows("attempts")
    current, initial = {}, {}
    for a in attempts:
        branch = a["group"], a["cut"]
        after = int(a["remaining_root_channels"])
        width = after + int(a["actual_deleted_channels"])
        initial.setdefault(branch, width)
        check(current.setdefault(branch, width) == width, "parent width")
        if int(a["retry_index"]) == 0:
            expected = min(ceil(initial[branch]/16), width - ceil(0.01 * initial[branch]))
            check(int(a["step_budget"]) == expected, "first-attempt removal budget")
        if a["accepted"] == "True":
            current[branch] = after
    print(f"Removal budgets and parent widths checked for {len(attempts)} attempts.")
    for g, n, accepted in [("B", 226, 219), ("C", 272, 267)]:
        part = [r for r in attempts if r["group"].startswith(g + "_")]
        check(len(part) == n and sum(r["accepted"] == "True" for r in part) == accepted, "attempt counts")
        for a in part:
            screen = float(a["accuracy_val_percent"]) > 90 and float(a["macro_recall_val"]) >= 0.82
            check(screen == (a["accepted"] == "True"), "retrospective eligibility")
            check(float(a["t_gen_after_ms"]) < float(a["t_gen_before_ms"]), "generation cost")
        print(f"{g}: {accepted}/{n} accepted, {sum(int(x['train_epochs']) for x in part)} fine-tuning epochs")
    scenarios = rows("scenarios")
    check(len(scenarios) == 27 and all(float(x["B"]) < min(float(x[g]) for g in "ACD") for x in scenarios), "27 scenarios")
    cells = {(float(r["gamma"]), float(r["R_kBps"]), r["stat"]) for r in scenarios}
    rates, multipliers = (137.5, 731.25, 2360), (1, 3, 5)
    check(cells == {(g, r, s) for g in multipliers for r in rates
                    for s in ("median", "mean", "p95")}, "Fig. 4 scenario grid")
    for g in multipliers:
        group = [r for r in scenarios if float(r["gamma"]) == g]
        check(len({float(r["A"]) for r in group}) == 1, "A runs locally")
        for rate in rates:
            times = {float(r["D"]) for r in group if float(r["R_kBps"]) == rate}
            check(len(times) == 1, "D is fixed across frame statistics")
    delta = [reduction(float(r["B"]), float(r["D"])) for r in scenarios]
    near(min(delta), 59.46)
    near(max(delta), 91.94)
    print(f"Fig. 4, B vs median-frame D: {min(delta):.2f}% to {max(delta):.2f}% lower predicted latency.")
    s03 = next(x for x in scenarios if float(x["R_kBps"]) == 137.5 and x["stat"] == "median" and float(x["gamma"]) == 5)
    for r in rows("s03"):
        near(float(r["t_hat_ms"]), float(s03[r["group"]]), 1e-5)
    print("B has the lowest predicted latency in all 27 scenarios.")
    for a in rows("architectures"):
        red = reduction(float(a["B_predicted_latency_ms"]), float(a["D_predicted_latency_ms"]))
        near(red, float(a["Latency_reduction_pct"]), 1e-5)
        print(f"{a['Architecture']}: predicted latency reduction {red:.2f}%")

def selection():
    profiles = rows("profiles")
    check(len(profiles) == 236, "B profiles")
    def best(rate, gamma, codec, floor=0.82):
        def cost(p):
            total = gamma * float(p["t_pre_ref_ms"]) + float(p["t_post_ref_ms"]) + float(p["frame_bytes_used"]) / rate
            if codec:
                total += gamma * float(p["sender_transform_ms"]) + float(p["receiver_transform_ms"])
            return total
        eligible = [p for p in profiles if float(p["macro_recall"]) >= floor and float(p["accuracy"]) >= 0.9]
        winner = min(eligible, key=cost)
        return winner, cost(winner), len(eligible)
    changes = Counter()
    settings = rows("sweep")
    check(len({(r["R_kBps"], r["gamma"]) for r in settings}) == 247, "sweep size")
    for r in settings:
        rate, gamma = float(r["R_kBps"]), float(r["gamma"])
        for codec, key, col, cut in [(True, "selected_with_codec", "with_ms", "cut_with"),
                                     (False, "selected_no_codec", "without_ms", "cut_without")]:
            winner, value, _ = best(rate, gamma, codec)
            near(value, float(r[col]), 1e-7)
            check(winner["cut"] == r[cut] and winner["candidate_id"] == r[key], "winner for " + r["condition"])
        if r["cut_with"] != r["cut_without"]:
            changes[r["cut_without"], r["cut_with"]] += 1
    check(changes == {("Stem","Block01"):19, ("Block01","Block05"):7, ("Block05","Block08"):5}, "boundary changes")
    print("Codec changes in 31 of 247 settings:", dict(changes))
    for floor, size, split, ms in [(0.82,236,"Block08",32.93), (0.83,228,"Block05",35.79)]:
        w, value, n = best(137.5, 5, True, floor)
        check(n == size and w["cut"] == split, "recall floor")
        near(value, ms)
        print(f"S03, recall floor {100*floor:.0f}%: {n} eligible, {split}, {value:.2f} ms, accuracy {100*float(w['accuracy']):.2f}%, macro-recall {100*float(w['macro_recall']):.2f}%")

def hardware():
    fixed = rows("fixed_count")
    keys = ["P50_ms","P95_ms","pi_j_per_success","pi_idle_increment_j_per_success","pi_average_power_w","duration_s"]
    results = {}
    for g in "ABCD":
        run = [r for r in fixed if r["group"] == g]
        check(len(run) == 4, "fixed-count runs")
        for r in run:
            near(float(r["pi_average_power_w"]) * float(r["duration_s"]) / 200, float(r["pi_j_per_success"]), 0.00001)
        results[g] = med(run, keys)
        print(f"Table 5, {g}: P50 {results[g][0]:.2f} ms, P95 {results[g][1]:.2f} ms, {results[g][2]:.3f} J/request, {results[g][3]:.3f} J/request above idle")
    gains = [reduction(x,y) for x,y in zip(results["B"], results["D"])]
    for i, target in [(0,61.55),(2,54.95),(3,38.17)]:
        near(gains[i],target)
    print(f"B vs D: P50 down {gains[0]:.2f}%, input energy per request down {gains[2]:.2f}%, above-idle energy per request down {gains[3]:.2f}%")
    runmap = {r["block_id"]:r for r in fixed}
    paired = [reduction(float(runmap[f"repeat-{i}-B"]["P50_ms"]), float(runmap[f"repeat-{i}-D"]["P50_ms"])) for i in range(1,5)]
    near(min(paired),61.43)
    near(max(paired),62.08)
    modes = ["EI","CI","Original-CECI","Proposed"]
    sweep = rows("fixed_latency")
    for cap, expected in [(0.5,74.46),(1,73.50),(2,63.14),(5,62.99),(10,63.60)]:
        vals = []
        for method in modes:
            run = [r for r in sweep if r["method"] == method and float(r["bw"]) == cap]
            check(len(run) == 4, "fixed latency")
            vals.append(med(run, ["P50"])[0])
        near(vals[-1],expected)
        print(f"Table 6, {cap} Mbit/s, P50 ms in table order:", " ".join(f"{x:.2f}" for x in vals))
    fixed_energy = rows("fixed_energy")
    for cap, expected in [(0.5,7.16),(2,17.94),(10,24.17)]:
        vals = {}
        for method in modes:
            run = [r for r in fixed_energy if r["method"] == method and float(r["bandwidth"]) == cap]
            check(len(run) == 3, "fixed energy")
            vals[method] = med(run, ["energy_per_success_j"])[0]
        gain = reduction(vals["Proposed"], vals["EI"])
        near(gain, expected)
        if cap == 2:
            near(reduction(vals["Proposed"], vals["CI"]),1.70)
        print(f"{cap} Mbit/s, energy per success vs EI down {gain:.2f}%")
    replay = rows("dynamic")
    dyn = {}
    for method in ["EI","CI","ORIG_CECI","PROP_CECI"]:
        run = [r for r in replay if r["method"] == method]
        check(len(run) == 3, "dynamic runs")
        for r in run:
            near(float(r["raw_energy_j"]) - 300 * float(r["raw_idle_w"]), float(r["raw_idle_adjusted_j"]), 1e-5)
        dyn[method] = med(run, ["P50","P95","raw_energy_j","raw_idle_adjusted_j"])
        check(sum(int(r["late"]) for r in run) == (0 if method == "PROP_CECI" else 3), "late results")
        print(f"Table 7, {method}, P50 ms, P95 ms, total J, above-idle J:", " ".join(f"{x:.2f}" for x in dyn[method]))
    gains = [reduction(x,y) for x,y in zip(dyn["PROP_CECI"], dyn["ORIG_CECI"])]
    near(gains[2],3.25)
    near(gains[3],57.72)
    print(f"300 s replay vs original split: input energy down {gains[2]:.2f}%, above-idle energy down {gains[3]:.2f}%")

if __name__ == "__main__":
    classification()
    archive()
    selection()
    hardware()
    print("All checks passed.")

