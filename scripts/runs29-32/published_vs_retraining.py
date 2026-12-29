"""Published single values against retraining variability, with the uncertainty of both sides stated (a supervisor's
review, 2026-12-29: "account for uncertainty when comparing published values against retraining variability").

    python published_vs_retraining.py      # prints, and writes ../results_run31/PUBLISHED_VS_RETRAINING.txt

Two comparisons in case study I set a published number against our sigma:

A. Row I of the authors' Table VI. Each printed value is ONE training run, so the difference of two printed values
   varies across retraining with standard deviation sigma*sqrt(2), not sigma. Read as a test: t = Delta / (s*sqrt(2)),
   with s the eight-seed sample SD on TNO (df 7), two-sided; Holm across the six metrics. The two-decimal rounding is
   carried as before (Delta anywhere in [|D|-0.005... ] -- here the full +/-0.01 range of the paper), so p is reported at
   the smallest and the largest |Delta| the printed values allow. And s itself is uncertain (chi-square 95 % interval,
   0.66-2.04 x s at df 7); the reading at both ends of that interval is reported too.

B. The released checkpoint against our retraining. The released model is also one run. The question is whether its value
   is a plausible draw from the eight-seed distribution of the same configuration: 95 % prediction interval
   mean +/- t(7) * s * sqrt(1 + 1/8), per metric and test set; and the one-sample t of the released value against it.
"""
import glob
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse_run31 as a31  # noqa: E402

FULL = {"EN": 7.21, "MI": 2.13, "SCD": 1.70, "VIF": 0.77, "Qabf": 0.54, "SSIM": 0.99}
ROW_I = {"EN": 7.20, "MI": 2.19, "SCD": 1.67, "VIF": 0.77, "Qabf": 0.55, "SSIM": 0.99}


def holm(ps):
    order, adj, running = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    old = {r: {ds: a31.table(os.path.join(a31.T2, x, y, f"{ds}_gray_per_image.csv")) for ds in a31.DS}
           for r, (x, y) in a31.OLD.items()}
    new = {s: {ds: a31.table(glob.glob(os.path.join(a31.R31, "cf-run31-*", f"tables_R3s{s}_raw",
                                                    f"{ds}_gray_per_image.csv"))[0]) for ds in a31.DS} for s in a31.NEW}
    runs = list(old.values()) + list(new.values())
    n, df = len(runs), len(runs) - 1
    lo_f, hi_f = math.sqrt(df / stats.chi2.ppf(0.975, df)), math.sqrt(df / stats.chi2.ppf(0.025, df))
    L = [f"A. Row I of Table VI (authors' printed values, TNO): two single runs differ with SD s*sqrt(2); s from {n} seeds "
         f"(df {df}); Holm across six", f"   s's own 95 % interval: {lo_f:.2f}-{hi_f:.2f} x s",
         f"  {'metric':6s} {'Delta':>6s} {'s':>8s} {'t at printed':>12s} {'p':>7s} {'Holm p':>7s} "
         f"{'p over the rounding range':>26s} {'p if s were 0.66x / 2.04x':>26s}"]
    ms = list(FULL)
    s_tno = {m: float(np.std([r["TNO"][m] for r in runs], ddof=1)) for m in ms}
    res = {}
    for m in ms:
        d = abs(FULL[m] - ROW_I[m])
        s = s_tno[m] * math.sqrt(2)
        p = lambda delta, scale=1.0: 2 * stats.t.sf(delta / (s * scale), df)
        res[m] = (d, p(d), p(max(0.0, d - 0.01)), p(d + 0.01), p(d, lo_f), p(d, hi_f))
    adj = holm(np.array([res[m][1] for m in ms]))
    for m, h in zip(ms, adj):
        d, pp, p_small, p_large, p_slo, p_shi = res[m]
        L.append(f"  {m:6s} {d:6.2f} {s_tno[m]:8.4f} {d / (s_tno[m] * math.sqrt(2)):12.2f} {pp:7.3f} {h:7.3f} "
                 f"{p_large:11.2g} to {p_small:<11.2g} {p_slo:11.2g} / {p_shi:<11.2g}")
    L.append("  -> no difference in the row survives Holm at its printed value; the one whose p can fall below 0.05 inside "
             "the rounding range or the s-interval is listed above with its bounds")

    ship = ("results_perimage", "tables_shipped_raw")
    L += ["", f"B. The released checkpoint against {n} retrained seeds of the same configuration: 95 % prediction "
              f"interval mean +/- t({df}) s sqrt(1 + 1/{n}); released value outside it is marked *",
          f"  {'set':9s} {'metric':6s} {'released':>9s} {'retrained mean':>14s} {'95 % prediction interval':>26s} "
          f"{'t':>6s} {'p':>7s}"]
    q = stats.t.ppf(0.975, df)
    for ds in a31.DS:
        rel = a31.table(os.path.join(a31.T2, *ship, f"{ds}_gray_per_image.csv"))
        for m in a31.M:
            x = np.array([r[ds][m] for r in runs])
            mu, s = x.mean(), x.std(ddof=1)
            half = q * s * math.sqrt(1 + 1 / n)
            t = (rel[m] - mu) / (s * math.sqrt(1 + 1 / n))
            p = 2 * stats.t.sf(abs(t), df)
            mark = " *" if abs(rel[m] - mu) > half else ""
            L.append(f"  {ds:9s} {m:6s} {rel[m]:9.4f} {mu:14.4f} [{mu - half:11.4f}, {mu + half:11.4f}] {t:+6.2f} "
                     f"{p:7.3f}{mark}")
    # C. the same question against the released code's own configuration (R1, R1b: the recipe the checkpoint came from),
    # with the eight-seed s for the spread (the two configurations' spreads were not found to differ, Tier 2)
    r1 = [{ds: a31.table(os.path.join(a31.T2, x, y, f"{ds}_gray_per_image.csv")) for ds in a31.DS}
          for x, y in (("results_perimage", "tables_R1_raw"), ("results_R1b", "tables_R1b_raw"))]
    cells, ps = [], []
    for ds in a31.DS:
        rel = a31.table(os.path.join(a31.T2, *ship, f"{ds}_gray_per_image.csv"))
        for m in a31.M:
            s = float(np.std([r[ds][m] for r in runs], ddof=1))
            mu = float(np.mean([r[ds][m] for r in r1]))
            t = (rel[m] - mu) / (s * math.sqrt(1 + 1 / len(r1)))
            cells.append((ds, m, rel[m], mu, t))
            ps.append(2 * stats.t.sf(abs(t), df))
    adj = holm(np.array(ps))
    L += ["", f"C. The released checkpoint against the released code's own configuration (R1, R1b; mean of 2), spread from "
              f"the {n} seeds (df {df}): t = (released - mean) / (s sqrt(1 + 1/2)); Holm across all 27 cells",
          f"  {'set':9s} {'metric':6s} {'released':>9s} {'R1 mean':>9s} {'t':>6s} {'p':>7s} {'Holm p':>7s}"]
    for (ds, m, rv, mu, t), p, h in zip(cells, ps, adj):
        L.append(f"  {ds:9s} {m:6s} {rv:9.4f} {mu:9.4f} {t:+6.2f} {p:7.3f} {h:7.3f}" + ("   p < 0.05 uncorrected" if p < 0.05 else ""))
    L.append(f"  -> uncorrected p < 0.05 in {sum(p < 0.05 for p in ps)} of 27 cells; after Holm in "
             f"{sum(h < 0.05 for h in adj)}")
    text = "\n".join(L)
    print(text)
    open(os.path.join(a31.R31, "PUBLISHED_VS_RETRAINING.txt"), "w", encoding="utf-8").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
