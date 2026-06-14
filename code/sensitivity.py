"""
Sensitivity analyses for the microplastic effect:

  S1: alternative weights matrices (queen contiguity; inverse-distance)
  S2: HPV-country-specific subgroup, adjusting for HPV 16/18 prevalence
  S3: smokeless-tobacco subgroup, adjusting for smokeless tobacco prevalence
  S4: fish / seafood supply as an additional dietary-structure covariate
  S5: combined HPV + smokeless subgroup

Each reports the sample size, the OLS and spatial-lag p90-vs-p10 microplastic
effect, the spatial autoregressive parameter, and the post-fit Moran's I.

Reads : data/country_panel.parquet, results/W{1,2,3}_*.parquet,
        results/iso_order.csv
Writes: results/sensitivity_results.json, results/sensitivity_summary.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from esda.moran import Moran
from libpysal import weights as lw

from spatial_models import (
    build_design,
    fit_ml_spatial,
    fit_ols,
    lm_tests_from_ols,
    morans_i,
    mp_effect_profile,
    rcs_knots,
    rcs_basis,
    select_spatial_model,
    w_from_sparse,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SEED = 20260423
np.random.seed(SEED)


def filter_and_align(
    panel: pd.DataFrame,
    needed_cols: list[str],
    iso_order_all: list[str],
    extra_cov: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = panel.dropna(subset=["mp_exposure", "lo_cc_asr"]).copy()
    df["log_lo_cc_asr"] = np.log(df["lo_cc_asr"].clip(lower=1e-6))
    df["log_gdp_pc"] = np.log(df["gdp_pc"].clip(lower=1e-6))
    knots = rcs_knots(df["mp_exposure"].to_numpy(), n=4)
    B = rcs_basis(df["mp_exposure"].to_numpy(), knots)
    rcs_cols = [f"mp_rcs{i+1}" for i in range(B.shape[1])]
    for i, c in enumerate(rcs_cols):
        df[c] = B[:, i]

    cov_cols = rcs_cols + ["smoking_prev", "alcohol_lpc", "log_gdp_pc", "urban_pct"]
    if extra_cov:
        cov_cols = cov_cols + extra_cov

    # Complete-case on all needed cols
    all_needed = needed_cols + cov_cols
    df = df.dropna(subset=all_needed).copy()

    # Align to iso_order (intersection)
    df = df[df["iso3"].isin(iso_order_all)].copy()
    # Stable sort on iso_order
    df["_rank"] = df["iso3"].map({iso: i for i, iso in enumerate(iso_order_all)})
    df = df.sort_values("_rank").drop(columns="_rank").reset_index(drop=True)
    return df, rcs_cols, cov_cols


def restrict_weights(w1_df: pd.DataFrame, iso_subset: list[str]) -> lw.W:
    sub = w1_df[w1_df["origin_iso3"].isin(iso_subset) & w1_df["neighbor_iso3"].isin(iso_subset)]
    W = w_from_sparse(sub, iso_subset)
    W.transform = "r"
    return W


def run_one_sensitivity(
    label: str,
    df: pd.DataFrame,
    rcs_cols: list[str],
    cov_cols: list[str],
    W: lw.W,
) -> dict:
    y = df["log_lo_cc_asr"].to_numpy()
    X_nc = df[cov_cols].to_numpy()
    X = sm.add_constant(X_nc, has_constant="add")

    out = {"label": label, "n": int(len(df))}
    try:
        ols_out, _ = fit_ols(y, X_nc, cov_cols)
        lm = lm_tests_from_ols(y, X, W)
        mi_ols = morans_i(np.array(ols_out["residuals"]), W, "OLS")
        chosen = select_spatial_model(lm, alpha=0.05)
        out.update(
            {
                "ols_adj_r2": ols_out["adj_r_squared"],
                "ols_aic": ols_out["aic"],
                "morans_I_ols": mi_ols["I"],
                "morans_I_ols_p": mi_ols["p_sim"],
                "LM_error_p": lm["LM_error"]["p"],
                "LM_lag_p": lm["LM_lag"]["p"],
                "RLM_error_p": lm["robust_LM_error"]["p"],
                "RLM_lag_p": lm["robust_LM_lag"]["p"],
                "selected_model": chosen,
            }
        )
        # MP effect (OLS)
        knots = rcs_knots(df["mp_exposure"].to_numpy(), n=4).tolist()
        ols_eff = mp_effect_profile(
            ols_out["coefficients"], rcs_cols, df["mp_exposure"].to_numpy(), knots
        )
        out["ols_mp_p90_vs_p10_est"] = ols_eff["estimate"]
        out["ols_mp_p90_vs_p10_p"] = ols_eff["p"]

        if chosen in ("SEM", "SLM"):
            sp, _ = fit_ml_spatial(chosen, y, X_nc, W, cov_cols)
            out["spatial_aic"] = sp["aic"]
            out["spatial_rho_or_lambda"] = sp["rho_or_lambda"]
            mi_sp = morans_i(np.array(sp["residuals"]), W, f"{chosen}")
            out["morans_I_spatial"] = mi_sp["I"]
            out["morans_I_spatial_p"] = mi_sp["p_sim"]
            sp_eff = mp_effect_profile(
                sp["coefficients"], rcs_cols, df["mp_exposure"].to_numpy(), knots
            )
            out["spatial_mp_p90_vs_p10_est"] = sp_eff["estimate"]
            out["spatial_mp_p90_vs_p10_p"] = sp_eff["p"]
        # Report non-MP covariates of interest
        out["coef_table"] = {}
        for name in cov_cols:
            c_ols = ols_out["coefficients"].get(name, {})
            out["coef_table"][name] = {
                "OLS_est": c_ols.get("estimate"),
                "OLS_p": c_ols.get("p"),
            }
        return out
    except Exception as e:
        out["error"] = str(e)[:300]
        return out


def main() -> None:
    panel = pd.read_parquet(DATA_DIR / "country_panel.parquet")
    iso_order_all = pd.read_csv(RESULTS_DIR / "iso_order.csv")["iso3"].tolist()

    w1_df = pd.read_parquet(RESULTS_DIR / "W1_knn5.parquet")
    w2_df = pd.read_parquet(RESULTS_DIR / "W2_queen.parquet")
    w3_df = pd.read_parquet(RESULTS_DIR / "W3_invdist.parquet")

    results: dict[str, dict] = {}

    # Core reference set — covariates required by primary model
    base_needed = [
        "iso3",
        "mp_exposure",
        "lo_cc_asr",
        "smoking_prev",
        "alcohol_lpc",
        "gdp_pc",
        "urban_pct",
    ]

    # --------------- S1: alternative W matrices ---------------
    print("S1 alternative W matrices ...")
    for W_label, W_df_long in [("W2_queen", w2_df), ("W3_invdist", w3_df)]:
        df, rcs_cols, cov_cols = filter_and_align(panel, base_needed, iso_order_all)
        iso_used = df["iso3"].tolist()
        W = restrict_weights(W_df_long, iso_used)
        results[f"S1_{W_label}"] = run_one_sensitivity(
            f"S1 {W_label}", df, rcs_cols, cov_cols, W
        )
        print(f"  S1 {W_label}: n={results[f'S1_{W_label}'].get('n')}")

    # --------------- S2: HPV-country-specific subgroup ---------------
    print("S2 HPV country-specific subgroup ...")
    sub = panel[panel["hpv_country_specific"] == True].copy()
    df, rcs_cols, cov_cols = filter_and_align(
        sub,
        base_needed + ["hpv16_18_normal_cytology_pct"],
        iso_order_all,
        extra_cov=["hpv16_18_normal_cytology_pct"],
    )
    iso_used = df["iso3"].tolist()
    W = restrict_weights(w1_df, iso_used)
    results["S2_HPV_country_specific"] = run_one_sensitivity(
        "S2 HPV country-specific subgroup", df, rcs_cols, cov_cols, W
    )
    print(f"  S2 HPV: n={results['S2_HPV_country_specific'].get('n')}")

    # --------------- S3: Smokeless tobacco subgroup ---------------
    print("S3 smokeless tobacco subgroup ...")
    df, rcs_cols, cov_cols = filter_and_align(
        panel,
        base_needed + ["smokeless_current_adult_pct"],
        iso_order_all,
        extra_cov=["smokeless_current_adult_pct"],
    )
    iso_used = df["iso3"].tolist()
    W = restrict_weights(w1_df, iso_used)
    results["S3_smokeless"] = run_one_sensitivity(
        "S3 smokeless subgroup", df, rcs_cols, cov_cols, W
    )
    print(f"  S3 smokeless: n={results['S3_smokeless'].get('n')}")

    # --------------- S4: Fish/seafood supply ---------------
    print("S4 fish/seafood supply ...")
    if panel["seafood_supply"].notna().sum() > 0:
        df, rcs_cols, cov_cols = filter_and_align(
            panel,
            base_needed + ["seafood_supply"],
            iso_order_all,
            extra_cov=["seafood_supply"],
        )
        iso_used = df["iso3"].tolist()
        W = restrict_weights(w1_df, iso_used)
        results["S4_seafood"] = run_one_sensitivity(
            "S4 fish/seafood supply", df, rcs_cols, cov_cols, W
        )
        print(f"  S4 seafood: n={results['S4_seafood'].get('n')}")
    else:
        results["S4_seafood"] = {"skipped": "seafood_supply all NA in panel"}

    # --------------- S5: HPV + smokeless combined ---------------
    print("S5 HPV (country-specific) + smokeless combined ...")
    sub = panel[panel["hpv_country_specific"] == True].copy()
    df, rcs_cols, cov_cols = filter_and_align(
        sub,
        base_needed + ["hpv16_18_normal_cytology_pct", "smokeless_current_adult_pct"],
        iso_order_all,
        extra_cov=["hpv16_18_normal_cytology_pct", "smokeless_current_adult_pct"],
    )
    iso_used = df["iso3"].tolist()
    W = restrict_weights(w1_df, iso_used)
    results["S5_HPV_plus_smokeless"] = run_one_sensitivity(
        "S5 HPV (country-specific) + smokeless", df, rcs_cols, cov_cols, W
    )
    print(f"  S5 combined: n={results['S5_HPV_plus_smokeless'].get('n')}")

    # Save
    out_path = RESULTS_DIR / "sensitivity_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))

    # Compact summary table
    rows = []
    for key, r in results.items():
        if r.get("error") or r.get("skipped"):
            rows.append(
                {"analysis": key, "status": r.get("error") or r.get("skipped")}
            )
            continue
        rows.append(
            {
                "analysis": key,
                "n": r.get("n"),
                "selected_model": r.get("selected_model"),
                "ols_MP_p90p10_est": r.get("ols_mp_p90_vs_p10_est"),
                "ols_MP_p90p10_p": r.get("ols_mp_p90_vs_p10_p"),
                "spatial_MP_p90p10_est": r.get("spatial_mp_p90_vs_p10_est"),
                "spatial_MP_p90p10_p": r.get("spatial_mp_p90_vs_p10_p"),
                "spatial_rho_lambda": r.get("spatial_rho_or_lambda", {}).get(
                    "estimate"
                ),
                "morans_I_spatial": r.get("morans_I_spatial"),
            }
        )
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(RESULTS_DIR / "sensitivity_summary.csv", index=False)
    print(f"summary -> {RESULTS_DIR / 'sensitivity_summary.csv'}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
