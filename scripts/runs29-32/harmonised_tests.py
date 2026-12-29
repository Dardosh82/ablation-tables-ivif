"""One decision rule for every verdict in the paper (a supervisor's review, 2026-12-29: "harmonize statistical tests and
multiplicity corrections"). The common rule: Welch's t at each comparison's own degrees of freedom, two-sided 5 %, Holm
within the comparison's nine-metric family (27 cells where a family spans three test sets). Most of the paper was
registered with it; this script applies it to the families that were not, and prints both readings side by side.

    python harmonised_tests.py          # writes ../results_run31/HARMONISED_TESTS.txt

1. Case study I's single-run variants (A2, A3, A4, A5; one seed each) were read with a 3-sigma threshold. Common-rule
   form: a single run against a reference mean of k runs is tested with t = (x - mean) / (s sqrt(1 + 1/k)), s the
   eight-seed sample SD of the reference configuration (df 7) -- Welch's form when one arm has one run, whose own
   spread is taken to be the reference's; the capacity term (A5 - A3, two single runs) uses s sqrt(2). Holm across the
   27 cells of each comparison.
2. LRRNet's positive control at five seeds (Run 6) was read against a fixed 2.776. Its untrained arm is recomputed from
   the recorded means and SDs (Welch needs only those); its half-budget and depth-1 arms, recorded as counts only, are
   bounded: Holm's smallest threshold over nine metrics needs |t| above the 0.05/9 quantile at the largest possible
   Welch df (8 for five against five), which exceeds 2.776, so no cell that failed the fixed value can pass Holm.
"""
import contextlib
import io
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import recompute_with_sigma8 as r   # noqa: E402  (S8, the loaders)

M, DS = r.a31.M, r.a31.DS
T3 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Tier3_CrossFuse")
T2 = os.path.dirname(HERE)
RUNS = {"A2": os.path.join(T3, "results_A2", "tables_A2_raw"), "A3": os.path.join(T3, "results_A3", "tables_A3_raw"),
        "A4": os.path.join(T3, "results_A4", "tables_A4_raw"), "A5": os.path.join(T3, "results_A5", "tables_A5_raw"),
        "R1": os.path.join(T2, "results_perimage", "tables_R1_raw"), "R1b": os.path.join(T2, "results_R1b", "tables_R1b_raw")}
DF = 7   # the eight-seed sigma


def holm(ps):
    order, adj, running = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def means(run, ds):
    return r.a31.table(os.path.join(RUNS[run], f"{ds}_gray_per_image.csv"))


def family(label, diff_fn, se_mult):
    t, rule3 = [], 0
    for ds in DS:
        for m in M:
            d, s = diff_fn(ds, m), r.S8[ds][m]
            rule3 += abs(d) / s >= 3
            t.append(d / (s * se_mult))
    t = np.array(t)
    p = 2 * stats.t.sf(np.abs(t), DF)
    adj = holm(p)
    sig = [(DS[i // 9], M[i % 9], round(float(t[i]), 2)) for i in np.nonzero(adj < 0.05)[0]]
    return (f"  {label:46s} 3-sigma rule {rule3:2d}/27 | t (df {DF}) uncorrected {int((p < 0.05).sum()):2d}/27 | "
            f"Holm {len(sig):2d}/27" + (f"  {sig}" if sig else ""))


def main():
    mu = {ds: {run: means(run, ds) for run in RUNS} for ds in DS}
    r1 = lambda ds, m: (mu[ds]["R1"][m] + mu[ds]["R1b"][m]) / 2
    k1 = math.sqrt(1 + 1 / 2)
    L = ["1. Case study I, single-run variants: 3-sigma rule against the common rule (eight-seed s, df 7, Holm across 27)"]
    L.append(family("A2 (internal SSL removed) vs R1 config", lambda ds, m: mu[ds]["A2"][m] - r1(ds, m), k1))
    L.append(family("A3 (CNN into L) vs R1 config: total effect", lambda ds, m: mu[ds]["A3"][m] - r1(ds, m), k1))
    L.append(family("A4 (Transformer into H) vs R1 config", lambda ds, m: mu[ds]["A4"][m] - r1(ds, m), k1))
    L.append(family("A5 (widened CNN) vs R1 config: architecture", lambda ds, m: mu[ds]["A5"][m] - r1(ds, m), k1))
    L.append(family("A5 - A3: capacity term", lambda ds, m: mu[ds]["A5"][m] - mu[ds]["A3"][m], math.sqrt(2)))

    # 2. LRRNet positive control, Run 6, untrained arm at n = 5 (05_RESULTS.md, Finding 1: mean and SD per arm)
    rec = {"Qabf": (0.4464, 0.0072, 0.1754, 0.0199), "VIF": (0.7865, 0.0063, 0.1365, 0.1137),
           "SSIM": (0.9235, 0.0076, 0.0127, 0.2709), "SCD": (1.3171, 0.0407, 0.2790, 0.3469),
           "MI": (2.4728, 0.0350, 1.3929, 0.4452), "EN": (6.9862, 0.0269, 6.2815, 0.3378),
           "SD": (42.8841, 0.9908, 29.5112, 9.3537), "SF": (10.9088, 0.2980, 9.0165, 2.9436),
           "AG": (4.0585, 0.1049, 3.3860, 0.9809)}
    names, t, df, p = [], [], [], []
    for m, (ma, sa, mb, sb) in rec.items():
        va, vb = sa ** 2 / 5, sb ** 2 / 5
        tt = (mb - ma) / math.sqrt(va + vb)
        d = (va + vb) ** 2 / (va ** 2 / 4 + vb ** 2 / 4)
        names.append(m); t.append(tt); df.append(d); p.append(2 * stats.t.sf(abs(tt), d))
    adj = holm(np.array(p))
    fixed = sum(abs(x) > 2.776 for x in t)
    L += ["", "2. LRRNet positive control (Run 6), untrained vs trained, five seeds each, from the recorded means and SDs",
          f"  fixed 2.776: {fixed} of 9 | Welch exact df uncorrected: {sum(x < 0.05 for x in p)} of 9 | "
          f"Welch + Holm: {sum(x < 0.05 for x in adj)} of 9"]
    for m, tt, d, pp, h in zip(names, t, df, p, adj):
        L.append(f"    {m:5s} t {tt:+7.2f}  df {d:4.1f}  p {pp:.2e}  Holm {h:.2e}" + ("  ns" if h >= 0.05 else ""))
    bound = stats.t.ppf(1 - 0.05 / 9 / 2, 8)
    L += [f"  half-budget and depth-1 arms (counts only on record): Holm's first threshold over nine metrics at the largest "
          f"Welch df for 5 vs 5 (8) is |t| > {bound:.2f}, above the fixed 2.776 they all failed, so 0 of 9 stands under "
          f"the common rule; with three seeds the df is lower and the threshold higher still"]
    text = "\n".join(L)
    print(text)
    open(os.path.join(r.a31.R31, "HARMONISED_TESTS.txt"), "w", encoding="utf-8").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
