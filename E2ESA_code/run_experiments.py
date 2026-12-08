#!/usr/bin/env python3
"""
Driver for the microbenchmark and cost-analysis suite
(manuscript: Cost Analysis appendix, subsections Detailed Cost
Derivations / Full-Model Cost Analysis / Implementation-Level
Microbenchmarks).

Runs three measured experiments plus one analytic table and writes:
  - results.json           raw numbers
  - microbench_tables.tex  LaTeX tables ready to paste

Configuration (matching Table tab:peruser_comm_latency_N40):
  n = 40 active users, p = 41, t = 1, 30 trials, fixed seed.
  d_min = n - K*t = 20 at K = 20, decoding threshold 2e + s <= 19.
  Offline preprocessing is generated DISTRIBUTEDLY via DN (no dealer):
  contribution-sum double sharings and DN multiplications batched by
  subset size, measured on a separate communication meter.

Experiments:
  A. Group-size sweep, benign network: K in {4, 5, 8, 10, 20}.
  B. Failure-rate grid over (e, s) at K = 20, crossing 2e+s = dmin-1.
  C. Decoding latency under threat load at K = 20.
  D. Analytic full-model cost table (FMNIST featured, degree-aware).
"""

import json
import math
from secagg_microbench import bench, next_prime, mv_poly_coeffs

N, T, TRIALS, SEED = 40, 1, 30, 7
P = next_prime(N)                      # 41
B = math.ceil(math.log2(P))            # 6 bits/element
K_LIST = (4, 5, 8, 10, 20)
K_STAR = 20
DMIN = N - K_STAR * T                  # 20
results = {"config": {"n": N, "p": P, "t": T, "trials": TRIALS,
                      "seed": SEED, "dmin_at_Kstar": DMIN}}

# --- A. K sweep, benign ------------------------------------------------------
print(f"Experiment A: K sweep (benign), n={N}, p={P}")
expA = []
for K in K_LIST:
    r = bench(N, T, K, e=0, s=0, trials=TRIALS, seed=SEED)
    expA.append(r)
    print(f"  K={K:2d} layer1={r['time_ms_layer1_open'][0]:.2f}ms "
          f"layer2={r['time_ms_layer2_local'][0]:.2f}ms "
          f"comm={r['per_user_bits'][0]:.0f}b "
          f"off={r['time_ms_offline_distributed'][0]:.0f}ms/"
          f"{r['offline_bits']:.0f}b/{r['offline_rounds']}rd "
          f"fail={r['failure_rate']}")
results["A_K_sweep"] = expA

# --- B. (e, s) failure grid at K=K_STAR --------------------------------------
# dmin = 40 - 20*1 = 20, threshold 2e + s <= 19
print(f"Experiment B: (e,s) failure grid, K={K_STAR}, dmin={DMIN}")
expB = []
GRID = [(0, 0), (0, 10), (0, DMIN - 1), (0, DMIN),
        (5, 0), (5, DMIN - 11), (5, DMIN - 10),
        ((DMIN - 1) // 2, 1), (DMIN // 2, 0)]
for e, s in GRID:
    r = bench(N, T, K_STAR, e=e, s=s, trials=TRIALS, seed=SEED)
    expB.append(r)
    tag = "IN " if r["within_threshold"] else "OUT"
    print(f"  [{tag}] e={e:2d} s={s:2d} 2e+s={2*e+s:2d} "
          f"fail={r['failure_rate']:.2f} reopen={r['reopen_events']}")
results["B_failure_grid"] = expB

# --- C. decoding latency under threat load, K=K_STAR --------------------------
print(f"Experiment C: decoding latency vs threat load, K={K_STAR}")
expC = []
for e, s in [(0, 0), (3, 5), (5, 9), (9, 0)]:
    r = bench(N, T, K_STAR, e=e, s=s, trials=TRIALS, seed=SEED)
    expC.append(r)
    print(f"  e={e:2d} s={s:2d} layer1={r['time_ms_layer1_open'][0]:.2f}"
          f"±{r['time_ms_layer1_open'][1]:.2f}ms")
results["C_latency_vs_threat"] = expC

# --- D. analytic full-model cost table (degree-aware) --------------------------
print("Experiment D: analytic full-model costs (degree-aware)")
coeffs = mv_poly_coeffs(N, P)
DEGREES = [i for i in range(2, len(coeffs)) if coeffs[i] != 0]
hs_mult = sum(i - 1 for i in DEGREES)
hs_comm_bits = 2 * hs_mult * 2 * B
hs_store_bits = 3 * B * hs_mult
MODELS = {"FMNIST": 28_900, "MNIST": 3_273_500, "CIFAR-10": 10_402_500}
FEATURED = "FMNIST"
fD = MODELS[FEATURED] / 8e6
expD = {"degrees": DEGREES, "hs": {"comm_bits": hs_comm_bits,
        "mults": hs_mult, "store_bits": hs_store_bits}, "per_K": {}}
for K in K_LIST:
    gs = [math.ceil(i / K) for i in DEGREES]
    comm = 2 * B * sum(gs)
    mults = sum(2 ** g - g - 1 for g in gs)
    store = sum(B * (2 ** g - g - 1) + 2 * B * g for g in gs)
    expD["per_K"][K] = {"comm_bits": comm, "mults": mults,
                        "store_bits": store}
    print(f"  K={K:2d} comm={comm} ({(1-comm/hs_comm_bits)*100:.1f}%) "
          f"mults={mults} store={store}")
results["D_fullmodel_analytic"] = expD

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

# --- LaTeX emission ------------------------------------------------------------


def pm(pair, nd=2):
    return f"${pair[0]:.{nd}f} \\pm {pair[1]:.{nd}f}$"


lines = []
lines.append("% ---- Table: microbenchmark, group-size sweep (Experiment A) ----")
lines.append(r"\begin{table}[!htb]")
lines.append(r"\centering")
lines.append(rf"\caption{{Measured per-coordinate microbenchmark for "
             rf"$n{{=}}{N}$, $p{{=}}{P}$, $t{{=}}{T}$ over {TRIALS} trials "
             r"(mean $\pm$ 95\% CI). Total is the sum of Layer-1 masked "
             r"openings with robust decoding and local Layer-2 combination. "
             r"Communication counts every transmitted field element, "
             r"including input sharing.}")
lines.append(r"\label{tab:microbench_k}")
lines.append(r"\setlength{\tabcolsep}{2.5pt}")
lines.append(r"\footnotesize")
lines.append(r"\begin{tabular}{lcccc}")
lines.append(r"\toprule")
lines.append(r"$K$ & Layer 1 (ms) & Layer 2 (ms) & Total (ms) & "
             r"Comm.\ (bits) \\")
lines.append(r"\midrule")
for r in expA:
    l1, l2 = r["time_ms_layer1_open"], r["time_ms_layer2_local"]
    tot = (l1[0] + l2[0], (l1[1] ** 2 + l2[1] ** 2) ** 0.5)
    lines.append(f"{r['K']} & {pm(l1)} & {pm(l2)} & {pm(tot)} & "
                 f"{r['per_user_bits'][0]:.0f} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")
lines.append("")

lines.append("% ---- Table: distributed offline preprocessing (Experiment A) ----")
lines.append(r"\begin{table}[!htb]")
lines.append(r"\centering")
lines.append(rf"\caption{{Measured cost of DN-based distributed offline "
             rf"preprocessing per coordinate ($n{{=}}{N}$, $p{{=}}{P}$, "
             rf"$t{{=}}{T}$, {TRIALS} trials, mean $\pm$ 95\% CI). "
             r"Communication and round counts are deterministic. Rounds "
             r"comprise one parallel double-sharing round plus "
             r"$g_{\max}-1$ multiplication rounds batched by subset size.}")
lines.append(r"\label{tab:microbench_offline}")
lines.append(r"\setlength{\tabcolsep}{4pt}")
lines.append(r"\footnotesize")
lines.append(r"\begin{tabular}{lccc}")
lines.append(r"\toprule")
lines.append(r"$K$ & Wall-clock (ms) & Comm.\ (bits) & Rounds \\")
lines.append(r"\midrule")
for r in expA:
    lines.append(f"{r['K']} & {pm(r['time_ms_offline_distributed'], 1)} & "
                 f"{r['offline_bits']:.0f} & {r['offline_rounds']} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")
lines.append("")

lines.append("% ---- Table: decoding failure rate over (e,s) (Experiment B) ----")
lines.append(r"\begin{table}[!htb]")
lines.append(r"\centering")
lines.append(rf"\caption{{Measured decoding failure rate over {TRIALS} "
             rf"trials for $n{{=}}{N}$, $K{{=}}{K_STAR}$, $t{{=}}{T}$, hence "
             rf"$d_{{\min}}{{=}}{DMIN}$. The empirical boundary matches the "
             rf"analytic threshold $2e+s \le d_{{\min}}-1 = {DMIN-1}$ "
             r"exactly.}")
lines.append(r"\label{tab:microbench_es}")
lines.append(r"\setlength{\tabcolsep}{5pt}")
lines.append(r"\footnotesize")
lines.append(r"\begin{tabular}{ccccc}")
lines.append(r"\toprule")
lines.append(r"$e$ & $s$ & $2e{+}s$ & Within threshold & Failure rate \\")
lines.append(r"\midrule")
for r in expB:
    flag = "yes" if r["within_threshold"] else "no"
    lines.append(f"{r['e']} & {r['s']} & {2 * r['e'] + r['s']} & {flag} & "
                 f"{r['failure_rate']:.2f} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")
lines.append("")

lines.append("% ---- Table: decoding latency vs threat load (Experiment C) ----")
lines.append(r"\begin{table}[!htb]")
lines.append(r"\centering")
lines.append(rf"\caption{{Layer-1 wall-clock time under increasing threat "
             rf"load ($n{{=}}{N}$, $K{{=}}{K_STAR}$, $t{{=}}{T}$, {TRIALS} "
             r"trials, mean $\pm$ 95\% CI). Decoding cost is dominated by "
             r"the number of injected errors $e$, whereas erasures at known "
             r"positions only shrink the linear system.}")
lines.append(r"\label{tab:microbench_latency}")
lines.append(r"\setlength{\tabcolsep}{8pt}")
lines.append(r"\footnotesize")
lines.append(r"\begin{tabular}{ccc}")
lines.append(r"\toprule")
lines.append(r"$(e, s)$ & $2e{+}s$ & Layer 1 (ms) \\")
lines.append(r"\midrule")
for r in expC:
    lines.append(f"$({r['e']}, {r['s']})$ & {2 * r['e'] + r['s']} & "
                 f"{pm(r['time_ms_layer1_open'])} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")
lines.append("")

lines.append("% ---- Table: full-model costs, degree-aware (Experiment D) ----")
lines.append(r"\begin{table}[!htb]")
lines.append(r"\centering")
lines.append(rf"\caption{{Per-user, per-round cost of evaluating the full "
             rf"MV polynomial on the {FEATURED} model ($C{{=}}0.40$, "
             rf"$d{{=}}{MODELS[FEATURED]/1000:.1f}$K, "
             rf"$M{{=}}{len(DEGREES)}$ monomials, degree-aware accounting), "
             r"excluding costs common to both methods. Percentages indicate "
             r"the change relative to Hi-SAFE.}")
lines.append(r"\label{tab:fullmodel_costs}")
lines.append(r"\setlength{\tabcolsep}{3pt}")
lines.append(r"\footnotesize")
lines.append(r"\begin{tabular}{lccc}")
lines.append(r"\toprule")
lines.append(r"Method & \makecell{Online Comm.\\(MB)} & "
             r"\makecell{Offline Comp.\\(\# 2-input mults)} & "
             r"\makecell{Storage\\(MB)} \\")
lines.append(r"\midrule")
def sci(v):
    """LaTeX scientific notation, e.g. 1.15\\times10^{7}."""
    m, e = f"{v:.2e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


lines.append(f"Hi-SAFE & {hs_comm_bits*fD:.1f} & "
             f"{sci(hs_mult*MODELS[FEATURED])} & "
             f"{hs_store_bits*fD:.1f} \\\\")
lines.append(r"\midrule")
for K in K_LIST:
    d_ = expD["per_K"][K]
    dc = (1 - d_["comm_bits"] / hs_comm_bits) * 100
    ds = (d_["store_bits"] / hs_store_bits - 1) * 100
    s_arrow = (f"($\\uparrow${ds:.1f}\\%)" if ds > 0
               else f"($\\downarrow${-ds:.1f}\\%)")
    lines.append(f"$K{{=}}{K}$ & {d_['comm_bits']*fD:.1f} "
                 f"($\\downarrow${dc:.1f}\\%) & "
                 f"{sci(d_['mults']*MODELS[FEATURED])} & "
                 f"{d_['store_bits']*fD:.1f} {s_arrow} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")

with open("microbench_tables.tex", "w") as f:
    f.write("\n".join(lines))
print("Wrote results.json and microbench_tables.tex")
