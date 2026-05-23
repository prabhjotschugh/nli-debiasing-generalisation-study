"""
make_tables.py
==============
Reads results/master_results.csv + per-run predictions.npz and produces
results/paper_tables.xlsx with paper-ready pivots.

Sheets:
   1  raw_results
   2  table2_baseline         baseline + hyp-only with CIs
   3  table4_methods          all 11 methods with CIs + per-heuristic
   4  hans_per_heuristic      lex / sub / con breakdown
   5  cross_dataset           SNLI-HANS vs MNLI-HANS per method
   6  cross_model             ELECTRA vs RoBERTa per method
   7  mcnemar_vs_baseline     every method vs baseline, HANS + in-domain
   8  mcnemar_vs_hyp_only     every method vs hyp_only
   9  mcnemar_pairwise        method x method p-value matrix (HANS)
  10  paper_summary           one-liner per (model, train_dataset)
  11  entailment_bias         entailment% on HANS for every method
  12  robustness_accuracy_tradeoff  HANS vs in-domain scatter data

Usage:
    python make_tables.py
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from nli_common import mcnemar_test, wilson_ci

ROOT     = Path(__file__).resolve().parent
CSV_PATH = ROOT / "results" / "master_results.csv"
OUTPUTS  = ROOT / "outputs"
OUT_PATH = ROOT / "results" / "paper_tables.xlsx"


# ---------------------------------------------------------------------------
# Helpers 
# ---------------------------------------------------------------------------

def _pct(x):
    if x is None or x == "" or (isinstance(x, float) and np.isnan(x)):
        return ""
    return round(100.0 * float(x), 2)


def _ci_str(lo, hi):
    if lo is None or hi is None or lo == "" or hi == "":
        return ""
    try:
        return f"[{100*float(lo):.2f}, {100*float(hi):.2f}]"
    except Exception:
        return ""


def _load_predictions(run_id: str) -> Optional[Dict[str, np.ndarray]]:
    p = OUTPUTS / run_id / "predictions.npz"
    if not p.exists():
        return None
    try:
        f = np.load(p, allow_pickle=False)
        return {k: f[k] for k in f.files}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Method display order (11 methods)
# ---------------------------------------------------------------------------
METHOD_ORDER = [
    "baseline", "hyp_only", "label_smooth",
    "ensemble", "poe",
    "dfl",
    "anli_aug", "contrastive_aug", "aggressive_aug",
    "conf_penalty",
]


def main():
    if not CSV_PATH.exists():
        raise SystemExit(f"No results CSV at {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    # Coerce numeric columns
    num_cols = [
        "accuracy", "accuracy_ci_lo", "accuracy_ci_hi",
        "hans_overall", "hans_overall_ci_lo", "hans_overall_ci_hi",
        "hans_lexical_overlap", "hans_lo_ci_lo", "hans_lo_ci_hi",
        "hans_subsequence", "hans_sub_ci_lo", "hans_sub_ci_hi",
        "hans_constituent", "hans_con_ci_lo", "hans_con_ci_hi",
        "entailment_pct", "neutral_pct", "contradiction_pct",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    in_df   = df[df["eval_dataset"].isin(["snli_test", "mnli_val_matched"])].copy()
    hans_df = df[df["eval_dataset"] == "hans"].copy()

    in_df = in_df.rename(columns={
        "accuracy":     "indomain_accuracy",
        "accuracy_ci_lo": "indomain_ci_lo",
        "accuracy_ci_hi": "indomain_ci_hi",
    })

    key = ["run_id", "model_short", "train_dataset", "method", "method_full", "hyperparams"]

    merged = pd.merge(
        in_df[key + ["indomain_accuracy", "indomain_ci_lo", "indomain_ci_hi", "n_eval"]],
        hans_df[key + [
            "hans_overall", "hans_overall_ci_lo", "hans_overall_ci_hi",
            "hans_lexical_overlap", "hans_lo_ci_lo", "hans_lo_ci_hi",
            "hans_subsequence", "hans_sub_ci_lo", "hans_sub_ci_hi",
            "hans_constituent", "hans_con_ci_lo", "hans_con_ci_hi",
            "entailment_pct",
        ]],
        on=key, how="outer",
    )

    # Pretty percentage + CI columns
    for col, lo, hi, tag in [
        ("indomain_accuracy",   "indomain_ci_lo",       "indomain_ci_hi",       "indomain"),
        ("hans_overall",        "hans_overall_ci_lo",   "hans_overall_ci_hi",   "hans"),
        ("hans_lexical_overlap","hans_lo_ci_lo",        "hans_lo_ci_hi",        "hans_lex"),
        ("hans_subsequence",    "hans_sub_ci_lo",       "hans_sub_ci_hi",       "hans_sub"),
        ("hans_constituent",    "hans_con_ci_lo",       "hans_con_ci_hi",       "hans_con"),
    ]:
        merged[f"{tag}_pct"] = merged[col].apply(_pct)
        merged[f"{tag}_95ci"] = merged.apply(lambda r: _ci_str(r[lo], r[hi]), axis=1)

    # Method sort order
    merged["_method_order"] = merged["method"].apply(
        lambda m: METHOD_ORDER.index(m) if m in METHOD_ORDER else 99)

    # ------------------------------------------------------------------ #
    # Sheet 2: table2_baseline
    # ------------------------------------------------------------------ #
    t2 = merged[merged["method"].isin(["baseline", "hyp_only"])].copy()
    t2 = t2.sort_values(["model_short", "train_dataset", "method"])
    t2_cols = ["model_short", "train_dataset", "method_full",
               "indomain_pct", "indomain_95ci",
               "hans_pct", "hans_95ci", "entailment_pct"]

    # ------------------------------------------------------------------ #
    # Sheet 3: table4_methods  (all 11)
    # ------------------------------------------------------------------ #
    t4 = merged.sort_values(
        ["model_short", "train_dataset", "_method_order", "hyperparams"]
    ).copy()
    t4_cols = [
        "model_short", "train_dataset", "method_full", "hyperparams",
        "indomain_pct", "indomain_95ci",
        "hans_pct", "hans_95ci",
        "hans_lex_pct", "hans_lex_95ci",
        "hans_sub_pct", "hans_sub_95ci",
        "hans_con_pct", "hans_con_95ci",
        "entailment_pct",
    ]

    # ------------------------------------------------------------------ #
    # Sheet 4: hans_per_heuristic
    # ------------------------------------------------------------------ #
    hans_h_cols = [
        "model_short", "train_dataset", "method_full", "hyperparams",
        "hans_pct", "hans_95ci",
        "hans_lex_pct", "hans_lex_95ci",
        "hans_sub_pct", "hans_sub_95ci",
        "hans_con_pct", "hans_con_95ci",
    ]

    # ------------------------------------------------------------------ #
    # Sheet 5: cross_dataset  (SNLI-HANS vs MNLI-HANS)
    # ------------------------------------------------------------------ #
    pivot_ds = merged.pivot_table(
        index=["model_short", "method_full", "hyperparams"],
        columns="train_dataset", values="hans_pct", aggfunc="first",
    ).reset_index()
    if "snli" in pivot_ds.columns and "mnli" in pivot_ds.columns:
        pivot_ds["delta_mnli_minus_snli"] = (
            pd.to_numeric(pivot_ds["mnli"], errors="coerce") -
            pd.to_numeric(pivot_ds["snli"], errors="coerce")
        ).round(2)

    # ------------------------------------------------------------------ #
    # Sheet 6: cross_model  (ELECTRA vs RoBERTa)
    # ------------------------------------------------------------------ #
    pivot_mdl = merged.pivot_table(
        index=["train_dataset", "method_full", "hyperparams"],
        columns="model_short", values="hans_pct", aggfunc="first",
    ).reset_index()
    if "electra" in pivot_mdl.columns and "roberta" in pivot_mdl.columns:
        pivot_mdl["delta_roberta_minus_electra"] = (
            pd.to_numeric(pivot_mdl["roberta"], errors="coerce") -
            pd.to_numeric(pivot_mdl["electra"], errors="coerce")
        ).round(2)

    # ------------------------------------------------------------------ #
    # Sheets 7-9: McNemar tests
    # ------------------------------------------------------------------ #
    mc_baseline_rows: List[Dict] = []
    mc_hyp_rows:      List[Dict] = []
    pairwise_blocks:  List[pd.DataFrame] = []

    for (model_s, train_ds), grp in merged.groupby(["model_short", "train_dataset"]):
        method_preds:    Dict[str, Dict[str, np.ndarray]] = {}
        method_full_map: Dict[str, str] = {}
        method_hp_map:   Dict[str, str] = {}

        for _, r in grp.iterrows():
            preds = _load_predictions(r["run_id"])
            if preds is None:
                continue
            mk = f"{r['method']}|{r['hyperparams']}"
            method_preds[mk]    = preds
            method_full_map[mk] = r["method_full"]
            method_hp_map[mk]   = r["hyperparams"]

        baseline_key = next((k for k in method_preds if k.startswith("baseline|")), None)
        hyp_key      = next((k for k in method_preds if k.startswith("hyp_only|")),  None)

        # vs baseline
        if baseline_key is not None:
            base_p = method_preds[baseline_key]
            for k, p in method_preds.items():
                if k == baseline_key:
                    continue
                row = {
                    "model_short":  model_s,
                    "train_dataset": train_ds,
                    "method_full":  method_full_map[k],
                    "hyperparams":  method_hp_map[k],
                }
                if ("hans_preds_binary" in p and "hans_preds_binary" in base_p
                        and "hans_labels_binary" in p):
                    mc = mcnemar_test(base_p["hans_preds_binary"],
                                       p["hans_preds_binary"],
                                       p["hans_labels_binary"])
                    row.update({
                        "hans_acc_baseline":  round(100*mc["acc_a"], 2),
                        "hans_acc_method":    round(100*mc["acc_b"], 2),
                        "hans_delta":         round(100*mc["delta_b_minus_a"], 2),
                        "hans_b":             mc["b"],
                        "hans_c":             mc["c"],
                        "hans_n_disagree":    mc["n_disagree"],
                        "hans_chi2":          round(mc["statistic"], 4),
                        "hans_p_value":       float(f"{mc['p_value']:.4g}"),
                        "hans_sig_05":        mc["p_value"] < 0.05,
                        "hans_sig_01":        mc["p_value"] < 0.01,
                    })
                if ("indomain_preds" in p and "indomain_preds" in base_p
                        and "indomain_labels" in p):
                    mc = mcnemar_test(base_p["indomain_preds"],
                                       p["indomain_preds"],
                                       p["indomain_labels"])
                    row.update({
                        "indomain_acc_baseline": round(100*mc["acc_a"], 2),
                        "indomain_acc_method":   round(100*mc["acc_b"], 2),
                        "indomain_delta":        round(100*mc["delta_b_minus_a"], 2),
                        "indomain_p_value":      float(f"{mc['p_value']:.4g}"),
                        "indomain_sig_05":       mc["p_value"] < 0.05,
                        "indomain_sig_01":       mc["p_value"] < 0.01,
                    })
                mc_baseline_rows.append(row)

        # vs hyp_only
        if hyp_key is not None:
            hyp_p = method_preds[hyp_key]
            for k, p in method_preds.items():
                if k == hyp_key:
                    continue
                row = {
                    "model_short":   model_s,
                    "train_dataset": train_ds,
                    "method_full":   method_full_map[k],
                    "hyperparams":   method_hp_map[k],
                }
                if ("hans_preds_binary" in p and "hans_preds_binary" in hyp_p
                        and "hans_labels_binary" in p):
                    mc = mcnemar_test(hyp_p["hans_preds_binary"],
                                       p["hans_preds_binary"],
                                       p["hans_labels_binary"])
                    row.update({
                        "hans_delta_vs_hyp": round(100*mc["delta_b_minus_a"], 2),
                        "hans_p_value":      float(f"{mc['p_value']:.4g}"),
                        "hans_sig_05":       mc["p_value"] < 0.05,
                        "hans_sig_01":       mc["p_value"] < 0.01,
                    })
                mc_hyp_rows.append(row)

        # pairwise HANS McNemar matrix
        keys_with_hans = sorted(
            [k for k, p in method_preds.items() if "hans_preds_binary" in p])
        if len(keys_with_hans) >= 2:
            n = len(keys_with_hans)
            mat = np.full((n, n), np.nan)
            for i, ki in enumerate(keys_with_hans):
                for j, kj in enumerate(keys_with_hans):
                    if i == j:
                        mat[i, j] = 1.0
                    elif i < j:
                        mc = mcnemar_test(
                            method_preds[ki]["hans_preds_binary"],
                            method_preds[kj]["hans_preds_binary"],
                            method_preds[kj]["hans_labels_binary"],
                        )
                        mat[i, j] = mat[j, i] = mc["p_value"]
            labels = [
                f"{method_full_map[k]} ({method_hp_map[k]})"
                for k in keys_with_hans
            ]
            block = pd.DataFrame(mat, index=labels, columns=labels).round(4)
            block.index.name = f"{model_s}/{train_ds}"
            pairwise_blocks.append(block)

    mc_baseline_df = pd.DataFrame(mc_baseline_rows)
    mc_hyp_df      = pd.DataFrame(mc_hyp_rows)

    # Bonferroni correction within each (model, train_dataset) group
    for d in (mc_baseline_df, mc_hyp_df):
        if "hans_p_value" in d.columns and len(d) > 0:
            d["hans_p_bonf"] = d.groupby(["model_short", "train_dataset"])[
                "hans_p_value"].transform(lambda s: np.minimum(1.0, s * len(s)))
            d["hans_sig_05_bonf"] = d["hans_p_bonf"] < 0.05
            d["hans_sig_01_bonf"] = d["hans_p_bonf"] < 0.01

    # ------------------------------------------------------------------ #
    # Sheet 10: paper_summary
    # ------------------------------------------------------------------ #
    summary_rows: List[Dict] = []
    for (m, t), g in merged.groupby(["model_short", "train_dataset"]):
        baseline = g[g["method"] == "baseline"]
        hyp      = g[g["method"] == "hyp_only"]
        has_hans = g["hans_overall"].notna()
        has_in   = g["indomain_accuracy"].notna()
        best_hans = g.loc[g.loc[has_hans, "hans_overall"].idxmax()] if has_hans.any() else None
        best_in   = g.loc[g.loc[has_in,   "indomain_accuracy"].idxmax()] if has_in.any() else None
        summary_rows.append({
            "model_short":      m,
            "train_dataset":    t,
            "baseline_indomain": _pct(baseline["indomain_accuracy"].iloc[0]) if len(baseline) else None,
            "baseline_hans":     _pct(baseline["hans_overall"].iloc[0])       if len(baseline) else None,
            "hyp_only_indomain": _pct(hyp["indomain_accuracy"].iloc[0])       if len(hyp)      else None,
            "hyp_only_hans":     _pct(hyp["hans_overall"].iloc[0])            if len(hyp)      else None,
            "best_hans_method":  best_hans["method_full"] if best_hans is not None else None,
            "best_hans_value":   _pct(best_hans["hans_overall"]) if best_hans is not None else None,
            "best_indomain_method": best_in["method_full"] if best_in is not None else None,
            "best_indomain_value":  _pct(best_in["indomain_accuracy"]) if best_in is not None else None,
        })
    summary_df = pd.DataFrame(summary_rows)

    # ------------------------------------------------------------------ #
    # Sheet 11: entailment_bias  (entailment% on HANS for every method)
    # ------------------------------------------------------------------ #
    bias_cols = ["model_short", "train_dataset", "method_full", "hyperparams", "entailment_pct"]
    bias_df = merged[bias_cols + ["_method_order"]].sort_values(
        ["model_short", "train_dataset", "_method_order", "hyperparams"]
    ).drop(columns=["_method_order"]).copy()

    # ------------------------------------------------------------------ #
    # Sheet 12: robustness_accuracy_tradeoff  (scatter: HANS vs in-domain)
    # ------------------------------------------------------------------ #
    tradeoff_df = merged[[
        "model_short", "train_dataset", "method_full", "hyperparams",
        "indomain_pct", "hans_pct", "_method_order",
    ]].sort_values(["model_short", "train_dataset", "_method_order"]).drop(
        columns=["_method_order"]).copy()

    # ------------------------------------------------------------------ #
    # Write Excel
    # ------------------------------------------------------------------ #
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="raw_results", index=False)
        t2[t2_cols].to_excel(xw, sheet_name="table2_baseline", index=False)
        t4[t4_cols].to_excel(xw, sheet_name="table4_methods", index=False)
        merged[hans_h_cols + ["_method_order"]].sort_values(
            ["model_short","train_dataset","_method_order"]).drop(
            columns=["_method_order"]).to_excel(
            xw, sheet_name="hans_per_heuristic", index=False)
        pivot_ds.to_excel(xw, sheet_name="cross_dataset", index=False)
        pivot_mdl.to_excel(xw, sheet_name="cross_model", index=False)
        if len(mc_baseline_df):
            mc_baseline_df.to_excel(xw, sheet_name="mcnemar_vs_baseline", index=False)
        if len(mc_hyp_df):
            mc_hyp_df.to_excel(xw, sheet_name="mcnemar_vs_hyp_only", index=False)
        if pairwise_blocks:
            startrow = 0
            for blk in pairwise_blocks:
                blk.to_excel(xw, sheet_name="mcnemar_pairwise", startrow=startrow)
                startrow += len(blk) + 3
        summary_df.to_excel(xw, sheet_name="paper_summary", index=False)
        bias_df.to_excel(xw, sheet_name="entailment_bias", index=False)
        tradeoff_df.to_excel(xw, sheet_name="robustness_accuracy_tradeoff", index=False)

    print(f"[ok] wrote {OUT_PATH}")
    print(f"     {len(df)} CSV rows | {len(merged)} experiments")
    print(f"     McNemar vs baseline: {len(mc_baseline_df)} rows")
    print(f"     McNemar vs hyp_only: {len(mc_hyp_df)} rows")
    print(f"     Pairwise blocks:     {len(pairwise_blocks)}")


if __name__ == "__main__":
    main()
