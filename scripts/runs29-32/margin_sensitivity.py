"""Equivalence margins: every TOST reading of the paper at +/-0.5, 1.0 and 1.75 pooled sigma, with the 90 % interval in
pooled sigma and the 95 % Welch interval in each metric's own units. Asked for by a supervisor's review (2026-12-29):
"reassess the +/-1.75 sigma margin using alternative margins, such as 0.5 and 1 sigma; report confidence intervals in the
original metric units". Exploratory: the registered verdicts were read at 1.75 sigma and stay as registered; this states
how much of each equivalence claim survives a stricter margin.

    python margin_sensitivity.py            # prints the tables and writes ../results_margins/margin_sensitivity.csv

TOST exactly as analyse_run9_multiplicity.py / analyse_run10.py / analyse_run12.py / analyse_run14.py / analyse_run21.py
compute it: difference of means in pooled sigma (sample SDs, ddof=1), Welch standard error and Welch-Satterthwaite df,
equivalent at margin m iff the 90 % interval lies inside (-m, +m) (two one-sided tests at 5 %). Guard: at 1.75 sigma the
counts must reproduce the paper's (23/27, 18/18 TNO, 18/18 RoadScene, 2/9, 7/9, MSRS SD and SCD) or nothing is printed.
Data: the per-checkpoint means re-scored by Run 29 (identical to the record: 236 of 248 to zero, Run 20's within 5e-5;
none of Run 20's is used here) and Run 21's MSRS rows.
"""
import csv
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
LRR = os.path.dirname(HERE)
M = ["EN", "MI", "SD", "SF", "AG", "VIF", "SCD", "Qabf", "SSIM"]
MARGINS = (0.5, 1.0, 1.75)


def load(path):
    out = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8-sig")):
        out[r["tag"]] = np.array([float(r[m]) for m in M])
    return out


def arm(rows, prefix, seeds):
    a = [rows[f"{prefix}seed{s}"] for s in seeds]
    assert len(a) == len(seeds), (prefix, seeds)
    return np.array(a)


def compare(alt, ref):
    """alt - ref per metric: d in pooled sigma, 90 % CI in sigma, 95 % Welch CI in units."""
    na, nr = len(alt), len(ref)
    va, vr = alt.var(axis=0, ddof=1), ref.var(axis=0, ddof=1)
    sp = np.sqrt(((na - 1) * va + (nr - 1) * vr) / (na + nr - 2))
    diff = alt.mean(axis=0) - ref.mean(axis=0)
    se_u = np.sqrt(va / na + vr / nr)
    df = (va / na + vr / nr) ** 2 / ((va / na) ** 2 / (na - 1) + (vr / nr) ** 2 / (nr - 1))
    q90, q95 = stats.t.ppf(0.95, df), stats.t.ppf(0.975, df)
    return dict(d=diff / sp, lo90=(diff - q90 * se_u) / sp, hi90=(diff + q90 * se_u) / sp, diff=diff,
                lo95=diff - q95 * se_u, hi95=diff + q95 * se_u, sp=sp, df=df, n=(na, nr))


def main():
    s16 = {ds: load(os.path.join(LRR, "results_run29", f"run29_src16_{ds}_means.csv")) for ds in ("TNO", "RoadScene")}
    r21 = load(os.path.join(LRR, "results_run21", "run21_MSRS.csv"))
    S8, S20, S5 = range(42, 50), range(42, 62), range(42, 47)
    FAMILIES = []   # (name, paper's count at 1.75, [(label, alt, ref, metrics)])
    for ds, paper in (("TNO", "23 of 27"), ):
        FAMILIES.append((f"Table IV, n = 8 ({ds}; Run 9)", paper,
                         [(f"{k} vs 4", arm(s16[ds], f"nb{k}_", S8), arm(s16[ds], "nb4_", S8), M) for k in (2, 6, 8)]))
    for ds in ("TNO", "RoadScene"):
        FAMILIES.append((f"Table IV, n = 20 ({ds}; Runs 10, 16)", "18 of 18",
                         [(f"{k} vs 4", arm(s16[ds], f"nb{k}_", S20), arm(s16[ds], "nb4_", S20), M) for k in (2, 6)]))
    FAMILIES.append(("Tied d4 vs published d4, n = 5 (TNO; Run 12)", "2 of 9",
                     [("tied d4 vs d4", arm(s16["TNO"], "m1tied_nb4_", S5), arm(s16["TNO"], "nb4_", S5), M)]))
    FAMILIES.append(("Tied d8 vs tied d4, n = 5 (TNO; Run 14)", "7 of 9",
                     [("tied d8 vs tied d4", arm(s16["TNO"], "m1tied_nb8_", S5), arm(s16["TNO"], "m1tied_nb4_", S5), M)]))
    FAMILIES.append(("Tied d8 vs published d4, MSRS (Run 21): the two metrics the paper calls equivalent",
                     "SD and SCD",
                     [("tied d8 vs d4", arm(r21, "m1tied_nb8_", range(62, 74)), arm(r21, "nb4_", S20), ["SD", "SCD"])]))
    EXPECT = {0: 23, 1: 18, 2: 18, 3: 2, 4: 7, 5: 2}

    rows_out, lines, ok = [], [], True
    for fi, (name, paper, comps) in enumerate(FAMILIES):
        cells = []
        for label, alt, ref, metrics in comps:
            c = compare(alt, ref)
            for m in metrics:
                j = M.index(m)
                cells.append((label, m, c, j))
        eq = {mg: sum(1 for _, _, c, j in cells if -mg < c["lo90"][j] and c["hi90"][j] < mg) for mg in MARGINS}
        if eq[1.75] != EXPECT[fi]:
            ok = False
            lines.append(f"GUARD FAILED: {name}: {eq[1.75]} equivalent at 1.75 sigma, the paper says {paper}")
        lines.append(f"\n{name}  (paper, 1.75 sigma: {paper})")
        lines.append(f"  equivalent at 0.5 sigma: {eq[0.5]} of {len(cells)}   at 1.0: {eq[1.0]} of {len(cells)}   "
                     f"at 1.75: {eq[1.75]} of {len(cells)}")
        lines.append(f"  {'comparison':20s} {'metric':6s} {'d':>6s} {'90% CI (sigma)':>17s} {'diff':>10s} "
                     f"{'95% CI (metric units)':>24s}  narrowest margin it is equivalent at")
        for label, m, c, j in cells:
            widest = max(abs(c["lo90"][j]), abs(c["hi90"][j]))
            lines.append(f"  {label:20s} {m:6s} {c['d'][j]:+6.2f} [{c['lo90'][j]:+6.2f}, {c['hi90'][j]:+6.2f}] "
                         f"{c['diff'][j]:+10.4f} [{c['lo95'][j]:+10.4f}, {c['hi95'][j]:+10.4f}]  {widest:.2f} sigma")
            rows_out.append(dict(family=name, comparison=label, metric=m, n_alt=c["n"][0], n_ref=c["n"][1],
                                 d_sigma=f"{c['d'][j]:.4f}", ci90_lo_sigma=f"{c['lo90'][j]:.4f}",
                                 ci90_hi_sigma=f"{c['hi90'][j]:.4f}", diff_units=f"{c['diff'][j]:.6f}",
                                 ci95_lo_units=f"{c['lo95'][j]:.6f}", ci95_hi_units=f"{c['hi95'][j]:.6f}",
                                 pooled_sigma_units=f"{c['sp'][j]:.6f}", welch_df=f"{c['df'][j]:.2f}",
                                 equivalent_at_0_5=int(-0.5 < c["lo90"][j] and c["hi90"][j] < 0.5),
                                 equivalent_at_1_0=int(-1.0 < c["lo90"][j] and c["hi90"][j] < 1.0),
                                 equivalent_at_1_75=int(-1.75 < c["lo90"][j] and c["hi90"][j] < 1.75),
                                 narrowest_margin_sigma=f"{widest:.4f}"))
    if not ok:
        print("\n".join(l for l in lines if l.startswith("GUARD")))
        return 1
    text = ("Equivalence at three margins (TOST, 5 %); exploratory, the registered verdicts were read at 1.75 sigma\n"
            "'narrowest margin' = the largest |bound| of the 90 % interval: the smallest margin at which the cell is "
            "equivalent" + "\n".join([""] + lines))
    print(text)
    out = os.path.join(LRR, "results_margins")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "margin_sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    open(os.path.join(out, "MARGIN_SENSITIVITY.txt"), "w", encoding="utf-8").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
