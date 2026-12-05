"""Analysis of the E0 pilot from the saved CSVs only (no re-simulation).

Pre-registered rules applied here:
* h* (best heuristic) is chosen per condition on VALIDATION boards, evaluated on TEST boards.
* J* = exact oracle where available; otherwise the best known subset value
  max(greedy, beam, all heuristics) -- a LOWER bound on the true oracle, so gaps are conservative.
* Gate G1 (decision D12): rho = mean(J* - J_h*) / mean(J* - J_random) >= 0.10 AND the paired
  bootstrap 95% CI of mean(J* - J_h*) excludes 0, in >= 1 condition.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .stats import holm, iqm, paired_bootstrap_mean_ci, ratio_of_means_ci, wilcoxon_p

HEUR = ["fifo", "dedup_latest", "jump_priority", "removal_effect"]
COND = ["setting", "p", "H", "B"]


def add_best_known(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    heur_max = rows[[f"J_{h}" for h in HEUR]].max(axis=1)
    exact = rows["J_exact_oracle"]
    approx = rows[["J_greedy_oracle", "J_beam_oracle"]].max(axis=1)
    rows["J_star"] = np.where(exact.notna(), exact, np.maximum(approx, heur_max))
    rows["heuristic_beats_approx_oracle"] = exact.isna() & (heur_max > approx + 1e-9)
    return rows


def oracle_gap_table(rows: pd.DataFrame, rho_threshold: float = 0.10) -> pd.DataFrame:
    rows = add_best_known(rows)
    out, pvals = [], {}
    for key, g in rows.groupby(COND):
        val, test = g[g.split == "val"], g[g.split == "test"]
        h_star = max(HEUR, key=lambda h: val[f"J_{h}"].mean())
        d = (test.J_star - test[f"J_{h_star}"]).to_numpy()
        den = (test.J_star - test.J_random).to_numpy()
        m, lo, hi = paired_bootstrap_mean_ci(d)
        rho, rlo, rhi = ratio_of_means_ci(d, den)
        dm, dlo, dhi = paired_bootstrap_mean_ci(den)
        p = wilcoxon_p(test.J_star, test[f"J_{h_star}"])
        k = "|".join(map(str, key))
        pvals[k] = p
        out.append({**dict(zip(COND, key)), "n_test": len(test), "oracle": test.oracle_kind.iloc[0],
                    "J_opt": test.J_opt.mean(), "J_empty": test.J_empty.mean(), "J_full_history": test.J_full_history.mean(),
                    "J_random": test.J_random.mean(), **{f"J_{h}": test[f"J_{h}"].mean() for h in HEUR},
                    "J_star": test.J_star.mean(), "h_star(val)": h_star,
                    "gap_mean": m, "gap_ci_lo": lo, "gap_ci_hi": hi,
                    "rand_gap_mean": dm, "rand_gap_ci_lo": dlo,
                    "rho": rho, "rho_ci_lo": rlo, "rho_ci_hi": rhi,
                    "gap_IQM": iqm(d), "frac_boards_gap_pos": float(np.mean(d > 1e-9)),
                    "frac_heur_beats_approx_oracle": float(test.heuristic_beats_approx_oracle.mean()),
                    "wilcoxon_p": p, "_k": k})
    df = pd.DataFrame(out)
    adj = holm(pvals)
    df["wilcoxon_p_holm"] = df["_k"].map(adj)
    df["selection_matters"] = df.rand_gap_ci_lo > 0
    df["gate_pass"] = (df.rho >= rho_threshold) & (df.gap_ci_lo > 0) & df.selection_matters
    return df.drop(columns="_k")


def greedy_validation(rows: pd.DataFrame) -> pd.DataFrame:
    ex = rows[rows.J_exact_oracle.notna()]
    out = []
    for key, g in ex.groupby(COND):
        den = (g.J_exact_oracle - g.J_random).clip(lower=1e-12)
        out.append({**dict(zip(COND, key)), "n": len(g),
                    "greedy_exact_match": float(np.isclose(g.J_greedy_oracle, g.J_exact_oracle).mean()),
                    "beam_exact_match": float(np.isclose(g.J_beam_oracle, g.J_exact_oracle).mean()),
                    "greedy_shortfall_mean": float((g.J_exact_oracle - g.J_greedy_oracle).mean()),
                    "beam_shortfall_mean": float((g.J_exact_oracle - g.J_beam_oracle).mean()),
                    "greedy_normalized": float(((g.J_greedy_oracle - g.J_random) / den)[den > 1e-9].mean()),
                    "exact_oracle_mean_size": float(g.exact_oracle_size.mean())})
    return pd.DataFrame(out)


def c2_table(rows: pd.DataFrame) -> pd.DataFrame:
    rows = add_best_known(rows[(rows.setting != "S1") & (rows.split == "test")])
    out = []
    for key, g in rows.groupby(COND):
        for h in ["fifo", "dedup_latest", "jump_priority"]:
            total = (g.J_star - g[f"J_{h}"]).to_numpy()
            # residual recomputed against J_star actually used (best known)
            Ls, Lsel = g[f"{h}__L_stale"].to_numpy(), g[f"{h}__L_select"].to_numpy()
            resid = total - Ls - Lsel
            row = {**dict(zip(COND, key)), "heuristic": h, "n": len(g), "total_gap": total.mean(),
                   "L_stale": Ls.mean(), "L_stale_ci": paired_bootstrap_mean_ci(Ls)[1:],
                   "L_select": Lsel.mean(), "residual": resid.mean(),
                   "stale_share": Ls.mean() / total.mean() if total.mean() > 1e-9 else np.nan,
                   "stale_fraction_in_M": g[f"{h}__stale_fraction"].mean()}
            if f"{h}__VF_old_regime_value" in g and g[f"{h}__VF_old_regime_value"].notna().any():
                vf = g[f"{h}__VF_old_regime_value"].to_numpy()
                m, lo, hi = paired_bootstrap_mean_ci(vf)
                row.update({"old_regime_value": m, "old_regime_value_ci": (lo, hi)})
            out.append(row)
    return pd.DataFrame(out)


def h2c_table(items: pd.DataFrame, eps: float = 1e-9) -> pd.DataFrame:
    it = items[items.split == "test"].copy()
    it["harmful"] = it.utility < -eps
    it["helpful"] = it.utility > eps
    out = []
    for key, g in it.groupby(["setting", "p", "B"]):
        inc, con = g[g.consistent == 0], g[g.consistent == 1]
        out.append({"setting": key[0], "p": key[1], "B": key[2], "n_items": len(g),
                    "frac_inconsistent": len(inc) / len(g),
                    "P(harmful|inconsistent)": inc.harmful.mean() if len(inc) else np.nan,
                    "P(harmful|consistent)": con.harmful.mean() if len(con) else np.nan,
                    "P(helpful|inconsistent)": inc.helpful.mean() if len(inc) else np.nan,
                    "P(inconsistent|harmful)": (g[g.harmful].consistent == 0).mean() if g.harmful.any() else np.nan,
                    "mean_u_inconsistent": inc.utility.mean() if len(inc) else np.nan,
                    "mean_u_consistent": con.utility.mean()})
    return pd.DataFrame(out)


def write_all(results_dir: Path, rho_threshold: float = 0.10) -> dict[str, pd.DataFrame]:
    rows = pd.read_csv(results_dir / "pilot_rows.csv.gz")
    items = pd.read_csv(results_dir / "pilot_items.csv.gz")
    tabs = {"oracle_gap": oracle_gap_table(rows, rho_threshold), "greedy_validation": greedy_validation(rows),
            "c2_decomposition": c2_table(rows), "h2c_validity_vs_harm": h2c_table(items)}
    for k, df in tabs.items():
        df.to_csv(results_dir / f"{k}.csv", index=False)
    return tabs
