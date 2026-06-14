"""
Spatial econometric analysis of the country-level microplastic / oral-cancer panel.

The microplastic exposure effect on log lip-and-oral-cavity cancer incidence is
first estimated by OLS with a restricted cubic spline, then re-examined after
accounting for spatial structure:

  1. Refit the adjusted OLS model (log LOCC ASR ~ RCS(MP exposure) + covariates).
  2. Moran's I on the OLS residuals under k-nearest-neighbour weights.
  3. Anselin's LM-lag, LM-error and robust variants.
  4. Choose a Spatial Lag (SLM) or Spatial Error (SEM) model by Anselin's rule.
  5. Fit the chosen model by maximum likelihood (spreg), plus a Spatial Durbin
     model as a robustness check.
  6. Recompute Moran's I on the spatial residuals.
  7. Apply the three-path decision rule for the microplastic effect.

The decision rule and model-selection criteria are fixed before the spatial
models are fitted.

Reads : data/country_panel.parquet, results/W1_knn5.parquet, results/iso_order.csv
Writes: results/{ols_baseline,lm_tests,spatial_primary,spatial_durbin,
        decision_rule}.json and results/coef_comparison.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from esda.moran import Moran
from libpysal import weights
from scipy import stats as sp_stats
from spreg import ML_Error, ML_Lag
from statsmodels.stats.diagnostic import het_breuschpagan

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260423
np.random.seed(SEED)


# Model: log(lo_cc_asr) ~ RCS(mp_exposure, 4 knots) + smoking_prev +
# alcohol_lpc + log(gdp_pc) + urban_pct


def rcs_knots(x: np.ndarray, n: int = 4) -> np.ndarray:
    """Harrell default RCS knot quantiles for n=4."""
    if n == 3:
        q = [0.10, 0.50, 0.90]
    elif n == 4:
        q = [0.05, 0.35, 0.65, 0.95]
    elif n == 5:
        q = [0.05, 0.275, 0.50, 0.725, 0.95]
    else:
        q = np.linspace(0.05, 0.95, n).tolist()
    return np.quantile(x, q)


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted cubic spline basis (Harrell). Returns (n, k-1) matrix."""
    x = np.asarray(x, dtype=float)
    k = len(knots)
    t = knots
    pos = lambda u: np.maximum(u, 0.0)
    basis = [x.copy()]
    denom = (t[-1] - t[0]) ** 2
    for j in range(k - 2):
        term = (
            pos(x - t[j]) ** 3
            - pos(x - t[k - 2]) ** 3 * (t[-1] - t[j]) / (t[-1] - t[k - 2])
            + pos(x - t[-1]) ** 3 * (t[k - 2] - t[j]) / (t[-1] - t[k - 2])
        ) / denom
        basis.append(term)
    return np.column_stack(basis)


def build_design(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (model_frame, rcs_col_names). Complete-case on required columns."""
    needed = [
        "iso3",
        "mp_exposure",
        "lo_cc_asr",
        "smoking_prev",
        "alcohol_lpc",
        "gdp_pc",
        "urban_pct",
    ]
    df = panel.dropna(subset=needed).copy()
    df["log_lo_cc_asr"] = np.log(df["lo_cc_asr"].clip(lower=1e-6))
    df["log_gdp_pc"] = np.log(df["gdp_pc"].clip(lower=1e-6))
    knots = rcs_knots(df["mp_exposure"].to_numpy(), n=4)
    B = rcs_basis(df["mp_exposure"].to_numpy(), knots)
    rcs_cols = [f"mp_rcs{i+1}" for i in range(B.shape[1])]
    for i, c in enumerate(rcs_cols):
        df[c] = B[:, i]
    # Also store knots on the frame as attr for reproducibility
    df.attrs["rcs_knots"] = knots.tolist()
    return df, rcs_cols


def w_from_sparse(df_edges: pd.DataFrame, iso_order: list[str]) -> weights.W:
    """Reconstruct libpysal W from long-form sparse table."""
    iso_to_idx = {iso: i for i, iso in enumerate(iso_order)}
    neighbors: dict[int, list[int]] = {i: [] for i in range(len(iso_order))}
    wts: dict[int, list[float]] = {i: [] for i in range(len(iso_order))}
    for _, r in df_edges.iterrows():
        i = iso_to_idx[r["origin_iso3"]]
        j = iso_to_idx[r["neighbor_iso3"]]
        neighbors[i].append(j)
        wts[i].append(float(r["weight"]))
    return weights.W(neighbors, wts, silence_warnings=True)


def lm_tests_from_ols(
    y: np.ndarray, X: np.ndarray, w: weights.W
) -> dict:
    """Anselin (1988, 2001) LM specification tests."""
    n = X.shape[0]
    Wmat = w.sparse.toarray()

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    sigma2 = float((e @ e) / n)

    # Scores
    eWe = float(e @ Wmat @ e)

    # T1 = tr((W' + W) W)
    T1 = float(np.trace((Wmat.T + Wmat) @ Wmat))

    # LM-error
    LM_err = (eWe / sigma2) ** 2 / T1

    # WXb
    WXb = Wmat @ (X @ beta)
    M = np.eye(n) - X @ XtX_inv @ X.T
    RJ = float((WXb @ M @ WXb) / sigma2 + T1)
    # LM-lag
    LM_lag = (eWe / sigma2) ** 2 / RJ

    # Robust LM-error  (Anselin, Bera, Florax, Yoon 1996)
    # RLM-error = ( (e'We/sigma2) - T1/RJ * (e'We/sigma2) )^2 / (T1 - T1^2/RJ)
    denom_rerr = T1 - (T1**2) / RJ
    num_rerr = (eWe / sigma2) - (T1 / RJ) * (eWe / sigma2)
    RLM_err = (num_rerr**2) / denom_rerr if denom_rerr > 0 else float("nan")

    # Robust LM-lag
    # RLM-lag = ( (e'We/sigma2) - (e'We/sigma2) )^2 / (RJ - T1)  -> equivalent form
    # Use standard: RLM-lag = ((eWe/sigma2) - T1 * (eWy/sigma2)/RJ )^2 / (RJ - T1)
    # For classical LM test implementation we use:
    # RLM-lag = ( eWy/sigma2 - eWe/sigma2 )^2 / (RJ - T1)
    eWy = float(e @ (Wmat @ y))
    RLM_lag = ((eWy / sigma2) - (eWe / sigma2)) ** 2 / (RJ - T1) if (RJ - T1) > 0 else float("nan")

    results = {
        "LM_error": {"stat": LM_err, "p": 1 - sp_stats.chi2.cdf(LM_err, df=1)},
        "LM_lag": {"stat": LM_lag, "p": 1 - sp_stats.chi2.cdf(LM_lag, df=1)},
        "robust_LM_error": {"stat": RLM_err, "p": 1 - sp_stats.chi2.cdf(RLM_err, df=1) if not np.isnan(RLM_err) else None},
        "robust_LM_lag": {"stat": RLM_lag, "p": 1 - sp_stats.chi2.cdf(RLM_lag, df=1) if not np.isnan(RLM_lag) else None},
        "n": int(n),
        "note": "Anselin LM tests on OLS residuals under W1 (k-NN k=5)",
    }
    return results


def select_spatial_model(lm: dict, alpha: float = 0.05) -> str:
    """
    Anselin's decision procedure (classical + robust tier).

    Classical tier:
      - LM-err sig, LM-lag not  -> SEM
      - LM-lag sig, LM-err not  -> SLM
      - Both sig                -> pick the more significant robust LM
    Robust tier (used when classical LMs are non-significant but robust are):
      - RLM-lag sig, RLM-err not -> SLM
      - RLM-err sig, RLM-lag not -> SEM
      - Neither                  -> OLS
    """
    p_err = lm["LM_error"]["p"]
    p_lag = lm["LM_lag"]["p"]
    rp_err = lm["robust_LM_error"].get("p")
    rp_lag = lm["robust_LM_lag"].get("p")

    if p_err < alpha and p_lag >= alpha:
        return "SEM"
    if p_lag < alpha and p_err >= alpha:
        return "SLM"
    if p_err < alpha and p_lag < alpha:
        if rp_err is not None and rp_lag is not None:
            return "SEM" if rp_err < rp_lag else "SLM"
        return "SEM"
    # Neither classical significant — check robust tier
    if rp_lag is not None and rp_err is not None:
        if rp_lag < alpha and rp_err >= alpha:
            return "SLM"
        if rp_err < alpha and rp_lag >= alpha:
            return "SEM"
    return "OLS"


def fit_ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict:
    """OLS via statsmodels for full inference; return a JSON-serializable summary."""
    Xc = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, Xc).fit()
    out = {
        "n": int(model.nobs),
        "k": int(Xc.shape[1]),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "aic": float(model.aic),
        "bic": float(model.bic),
        "log_likelihood": float(model.llf),
        "fstat": float(model.fvalue),
        "fpvalue": float(model.f_pvalue),
        "coefficients": {},
    }
    all_names = ["const"] + names
    for i, n in enumerate(all_names):
        out["coefficients"][n] = {
            "estimate": float(model.params[i]),
            "std_error": float(model.bse[i]),
            "t": float(model.tvalues[i]),
            "p": float(model.pvalues[i]),
            "ci_low": float(model.conf_int()[i][0]),
            "ci_high": float(model.conf_int()[i][1]),
        }
    # Heteroscedasticity
    try:
        bp = het_breuschpagan(model.resid, Xc)
        out["breusch_pagan"] = {"lm": float(bp[0]), "lm_p": float(bp[1])}
    except Exception:
        out["breusch_pagan"] = None
    out["residuals"] = model.resid.tolist()
    out["fitted"] = model.fittedvalues.tolist()
    return out, model


def morans_i(resid: np.ndarray, w: weights.W, label: str) -> dict:
    mi = Moran(resid, w, permutations=999)
    return {
        "label": label,
        "I": float(mi.I),
        "expected_I": float(mi.EI),
        "variance": float(mi.VI_norm),
        "z_norm": float(mi.z_norm),
        "p_norm": float(mi.p_norm),
        "p_sim": float(mi.p_sim),
        "n_permutations": 999,
    }


def fit_ml_spatial(kind: str, y: np.ndarray, X_nc: np.ndarray, w: weights.W, names: list[str]) -> dict:
    """Fit ML_Lag (SLM) or ML_Error (SEM). X_nc has NO constant column."""
    y_col = y.reshape(-1, 1)
    if kind == "SLM":
        model = ML_Lag(y_col, X_nc, w=w, method="full", name_y="log_lo_cc_asr", name_x=names)
        rho_lambda = float(np.asarray(model.rho).ravel()[0])
        coef_label = "rho"
    elif kind == "SEM":
        model = ML_Error(y_col, X_nc, w=w, method="full", name_y="log_lo_cc_asr", name_x=names)
        rho_lambda = float(np.asarray(model.lam).ravel()[0])
        coef_label = "lambda"
    else:
        raise ValueError(kind)
    _s = lambda v: float(np.asarray(v).ravel()[0]) if v is not None else None
    out = {
        "kind": kind,
        "n": int(model.n),
        "k": int(model.k),
        "log_likelihood": _s(model.logll),
        "aic": _s(model.aic),
        "sig2": _s(model.sig2),
        "rho_or_lambda": {"label": coef_label, "estimate": rho_lambda},
        "pr2": _s(getattr(model, "pr2", np.nan)),
        "coefficients": {},
    }
    # Coefficient table (constant first in spreg)
    betas = np.asarray(model.betas).ravel()
    ses = np.sqrt(np.diag(model.vm)) if hasattr(model, "vm") else None
    coef_names = ["const"] + names
    # spreg appends rho/lambda at the end
    if kind == "SLM":
        coef_names_full = coef_names + ["W_y"]  # rho
    else:
        coef_names_full = coef_names + ["lambda"]
    for i, n in enumerate(coef_names_full):
        entry = {"estimate": float(betas[i])}
        if ses is not None and i < len(ses):
            se = float(ses[i])
            entry["std_error"] = se
            if se > 0:
                z = float(betas[i]) / se
                entry["z"] = z
                entry["p"] = float(2 * (1 - sp_stats.norm.cdf(abs(z))))
                entry["ci_low"] = float(betas[i]) - 1.96 * se
                entry["ci_high"] = float(betas[i]) + 1.96 * se
        out["coefficients"][n] = entry
    out["residuals"] = model.u.ravel().tolist()
    out["predictions"] = model.predy.ravel().tolist()
    return out, model


def decision_rule(
    ols_mp_coef: dict,
    spatial_mp_coef: dict,
) -> dict:
    """
    Three-path MP effect rule (pre-specified).
    ols_mp_coef and spatial_mp_coef are dicts with 'estimate', 'p', optionally 'ci_low/high'.
    'estimate' here is the *sum* of RCS basis coefficients OR the linear MP term if spline collapses.
    """
    ols_est = ols_mp_coef["estimate"]
    sp_est = spatial_mp_coef["estimate"]
    sp_p = spatial_mp_coef.get("p")

    same_sign = (ols_est * sp_est) > 0 and np.isfinite(ols_est) and np.isfinite(sp_est)

    if sp_p is not None and same_sign and sp_p <= 0.10:
        path = "A"
        rule = "same sign AND p <= 0.10 -> primary result"
    elif sp_p is not None and same_sign and 0.10 < sp_p <= 0.20:
        path = "B"
        rule = "same sign AND 0.10 < p <= 0.20 -> hypothesis-generating after spatial adjustment"
    else:
        path = "C"
        rule = "sign flip OR p > 0.20 -> honest null reporting"

    return {
        "path": path,
        "rule_applied": rule,
        "ols_mp_effect_at_median": ols_est,
        "spatial_mp_effect_at_median": sp_est,
        "spatial_mp_p": sp_p,
        "same_sign_as_ols": bool(same_sign),
    }


def _contrast(
    model_coeffs: dict,
    rcs_cols: list[str],
    knots: list[float],
    x_lo: float,
    x_hi: float,
) -> dict:
    """Compute a single RCS contrast with delta-method SE (independent-SE bound)."""

    def basis_at(x: float) -> np.ndarray:
        return rcs_basis(np.array([x]), np.asarray(knots))[0]

    delta_b = basis_at(x_hi) - basis_at(x_lo)
    coefs = np.array([model_coeffs[c]["estimate"] for c in rcs_cols])
    point = float(delta_b @ coefs)
    ses = np.array([model_coeffs[c].get("std_error") or np.nan for c in rcs_cols])
    if np.all(np.isfinite(ses)):
        var_point = float(np.sum((delta_b**2) * (ses**2)))
        se_point = float(np.sqrt(var_point))
        if se_point > 0:
            z = point / se_point
            p = float(2 * (1 - sp_stats.norm.cdf(abs(z))))
            ci_lo = point - 1.96 * se_point
            ci_hi = point + 1.96 * se_point
        else:
            z = float("nan"); p = float("nan"); ci_lo = float("nan"); ci_hi = float("nan")
    else:
        se_point = float("nan"); z = float("nan"); p = float("nan"); ci_lo = float("nan"); ci_hi = float("nan")
    return {
        "x_lo": x_lo,
        "x_hi": x_hi,
        "estimate": point,
        "std_error": se_point if np.isfinite(se_point) else None,
        "z": z if np.isfinite(z) else None,
        "p": p if np.isfinite(p) else None,
        "ci_low": ci_lo if np.isfinite(ci_lo) else None,
        "ci_high": ci_hi if np.isfinite(ci_hi) else None,
    }


def mp_effect_profile(
    model_coeffs: dict, rcs_cols: list[str], panel_mp: np.ndarray, knots: list[float]
) -> dict:
    """
    Full MP effect profile: multiple contrasts + predicted-value curve.
    For decision rule, we use the 90th vs 10th percentile contrast as the
    headline "exposure-response" effect size — most robust to non-monotonic
    splines.
    """
    x_p10, x_p50, x_p90 = [float(np.quantile(panel_mp, q)) for q in (0.10, 0.50, 0.90)]
    q25, q75 = float(np.quantile(panel_mp, 0.25)), float(np.quantile(panel_mp, 0.75))

    contrasts = {
        "p90_vs_p10": _contrast(model_coeffs, rcs_cols, knots, x_p10, x_p90),
        "p90_vs_p50": _contrast(model_coeffs, rcs_cols, knots, x_p50, x_p90),
        "p50_vs_p10": _contrast(model_coeffs, rcs_cols, knots, x_p10, x_p50),
        "median_iqr": _contrast(
            model_coeffs, rcs_cols, knots, x_p50 - (q75 - q25) / 2.0, x_p50 + (q75 - q25) / 2.0
        ),
    }

    # Predicted-value curve (200 points) at covariate averages (used for Figure 3)
    xs = np.linspace(float(np.min(panel_mp)), float(np.max(panel_mp)), 200)
    B = rcs_basis(xs, np.asarray(knots))
    coefs = np.array([model_coeffs[c]["estimate"] for c in rcs_cols])
    preds = (B @ coefs).tolist()

    # Headline effect for decision rule = p90 vs p10
    headline = contrasts["p90_vs_p10"].copy()

    return {
        "headline_contrast": "p90_vs_p10",
        "estimate": headline["estimate"],
        "p": headline["p"],
        "ci_low": headline["ci_low"],
        "ci_high": headline["ci_high"],
        "all_contrasts": contrasts,
        "predicted_curve_x": xs.tolist(),
        "predicted_curve_y": preds,
        "knots_used": list(knots),
        "panel_mp_quantiles": {"p10": x_p10, "p50": x_p50, "p90": x_p90, "q25": q25, "q75": q75},
    }


def main() -> None:
    panel = pd.read_parquet(DATA_DIR / "country_panel.parquet")
    df, rcs_cols = build_design(panel)
    iso_order_all = pd.read_csv(RESULTS_DIR / "iso_order.csv")["iso3"].tolist()

    # Intersect panel countries with iso_order (weights matrix order)
    df = df[df["iso3"].isin(iso_order_all)].copy()
    df = df.set_index("iso3").reindex(iso_order_all).reset_index()
    df = df.dropna(subset=rcs_cols + ["smoking_prev", "alcohol_lpc", "log_gdp_pc", "urban_pct", "log_lo_cc_asr"]).copy()
    iso_used = df["iso3"].tolist()
    print(f"OLS/SEM/SLM sample: n={len(df)}")

    # Rebuild W1 restricted to iso_used
    w1_df = pd.read_parquet(RESULTS_DIR / "W1_knn5.parquet")
    w1_df = w1_df[w1_df["origin_iso3"].isin(iso_used) & w1_df["neighbor_iso3"].isin(iso_used)]
    W1 = w_from_sparse(w1_df, iso_used)
    # If any country now has zero neighbors, re-row-standardize
    W1.transform = "r"

    # Build y and X
    y = df["log_lo_cc_asr"].to_numpy()
    cov_cols = rcs_cols + ["smoking_prev", "alcohol_lpc", "log_gdp_pc", "urban_pct"]
    X_nc = df[cov_cols].to_numpy()  # no constant
    X = sm.add_constant(X_nc, has_constant="add")

    # ---------------- OLS baseline ----------------
    ols_out, ols_model = fit_ols(y, X_nc, cov_cols)
    (RESULTS_DIR / "ols_baseline.json").write_text(json.dumps(ols_out, indent=2))
    print(f"OLS adj R2 = {ols_out['adj_r_squared']:.4f}; AIC = {ols_out['aic']:.2f}")

    # Moran's I on OLS residuals
    mi_ols = morans_i(np.array(ols_out["residuals"]), W1, "OLS residuals under W1")
    print(f"Moran's I (OLS): I={mi_ols['I']:.4f} p_sim={mi_ols['p_sim']:.4f}")

    # ---------------- LM tests ----------------
    lm = lm_tests_from_ols(y, X, W1)
    lm_out = {"tests": lm, "morans_I_ols": mi_ols, "W": "W1_knn5"}
    (RESULTS_DIR / "lm_tests.json").write_text(json.dumps(lm_out, indent=2))
    print(f"LM-error: {lm['LM_error']['stat']:.3f} p={lm['LM_error']['p']:.4f}")
    print(f"LM-lag  : {lm['LM_lag']['stat']:.3f} p={lm['LM_lag']['p']:.4f}")
    print(f"RLM-err : {lm['robust_LM_error']['stat']:.3f} p={lm['robust_LM_error']['p']}")
    print(f"RLM-lag : {lm['robust_LM_lag']['stat']:.3f} p={lm['robust_LM_lag']['p']}")

    chosen = select_spatial_model(lm, alpha=0.05)
    print(f"Anselin decision -> {chosen}")

    # ---------------- Fit primary spatial model ----------------
    primary = None
    if chosen in ("SEM", "SLM"):
        spatial_out, spatial_model = fit_ml_spatial(chosen, y, X_nc, W1, cov_cols)
        primary = spatial_out
        (RESULTS_DIR / "spatial_primary.json").write_text(json.dumps(spatial_out, indent=2))
        # Post-fit Moran's I
        mi_sp = morans_i(np.array(spatial_out["residuals"]), W1, f"{chosen} residuals under W1")
        spatial_out["moran_postfit"] = mi_sp
        (RESULTS_DIR / "spatial_primary.json").write_text(json.dumps(spatial_out, indent=2))
        print(f"{chosen} Moran's I post-fit: I={mi_sp['I']:.4f} p_sim={mi_sp['p_sim']:.4f}")

    # Also fit SEM, SLM, SDM (SDM via ML_Lag with WX) for reporting even if not chosen
    try:
        if chosen != "SLM":
            sp_slm, _ = fit_ml_spatial("SLM", y, X_nc, W1, cov_cols)
            (RESULTS_DIR / "spatial_slm.json").write_text(json.dumps(sp_slm, indent=2))
        if chosen != "SEM":
            sp_sem, _ = fit_ml_spatial("SEM", y, X_nc, W1, cov_cols)
            (RESULTS_DIR / "spatial_sem.json").write_text(json.dumps(sp_sem, indent=2))
    except Exception as e:
        print(f"aux spatial fit failed: {e}")

    # SDM (approximate): y = rho W y + X beta + W X theta + e
    try:
        WX = W1.sparse.toarray() @ X_nc
        XnX = np.hstack([X_nc, WX])
        sdm_names = cov_cols + [f"W_{c}" for c in cov_cols]
        sdm_out, _ = fit_ml_spatial("SLM", y, XnX, W1, sdm_names)
        sdm_out["kind"] = "SDM (ML_Lag on [X, WX])"
        (RESULTS_DIR / "spatial_durbin.json").write_text(json.dumps(sdm_out, indent=2))
        print(f"SDM AIC = {sdm_out['aic']:.2f}")
    except Exception as e:
        print(f"SDM failed: {e}")

    # ---------------- MP effect at median + decision rule ----------------
    knots = df.attrs["rcs_knots"] if hasattr(df, "attrs") and "rcs_knots" in df.attrs else None
    # Recover knots from stored design if attrs were lost after re-assign
    if knots is None:
        knots = rcs_knots(df["mp_exposure"].to_numpy(), n=4).tolist()

    ols_effect = mp_effect_profile(ols_out["coefficients"], rcs_cols, df["mp_exposure"].to_numpy(), knots)
    if primary is not None:
        primary_effect = mp_effect_profile(primary["coefficients"], rcs_cols, df["mp_exposure"].to_numpy(), knots)
    else:
        primary_effect = ols_effect  # OLS was chosen

    # Linear (non-spline) MP benchmark for a sign-consistency check
    try:
        X_lin = df[["mp_exposure", "smoking_prev", "alcohol_lpc", "log_gdp_pc", "urban_pct"]].to_numpy()
        Xc_lin = sm.add_constant(X_lin, has_constant="add")
        lin_model = sm.OLS(y, Xc_lin).fit()
        linear_benchmark = {
            "mp_linear_coef": float(lin_model.params[1]),
            "mp_linear_se": float(lin_model.bse[1]),
            "mp_linear_p": float(lin_model.pvalues[1]),
            "mp_linear_ci": [float(lin_model.conf_int()[1][0]), float(lin_model.conf_int()[1][1])],
            "adj_r2": float(lin_model.rsquared_adj),
        }
    except Exception as e:
        linear_benchmark = {"error": str(e)}

    decision = decision_rule(
        {"estimate": ols_effect["estimate"], "p": ols_effect["p"]},
        {"estimate": primary_effect["estimate"], "p": primary_effect["p"]},
    )
    decision["rcs_knots"] = knots
    decision["ols_effect_full"] = ols_effect
    decision["spatial_effect_full"] = primary_effect
    decision["chosen_model"] = chosen
    decision["linear_benchmark"] = linear_benchmark
    decision["contrast_used_for_decision"] = "p90_vs_p10"
    (RESULTS_DIR / "decision_rule.json").write_text(json.dumps(decision, indent=2))

    # ---------------- Coefficient comparison table ----------------
    rows = []
    for name in cov_cols:
        row = {"variable": name}
        row["OLS_estimate"] = ols_out["coefficients"][name]["estimate"]
        row["OLS_p"] = ols_out["coefficients"][name]["p"]
        if primary is not None and name in primary["coefficients"]:
            row[f"{chosen}_estimate"] = primary["coefficients"][name]["estimate"]
            row[f"{chosen}_p"] = primary["coefficients"][name].get("p")
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "coef_comparison.csv", index=False)

    def _fmt_p(p):
        return f"{p:.4g}" if p is not None else "NA"

    print("\n=== PRE-SPECIFIED DECISION RULE (p90 vs p10 contrast) ===")
    print(f"  OLS MP effect (p90 vs p10): {decision['ols_mp_effect_at_median']:+.4f} p={_fmt_p(ols_effect['p'])}")
    print(f"  {chosen} MP effect (p90 vs p10): {decision['spatial_mp_effect_at_median']:+.4f} p={_fmt_p(decision['spatial_mp_p'])}")
    lb_coef = linear_benchmark.get('mp_linear_coef')
    lb_p = linear_benchmark.get('mp_linear_p')
    print(f"  Linear benchmark MP coef: {lb_coef if lb_coef is None else f'{lb_coef:+.4f}'}  p={_fmt_p(lb_p)}")
    print(f"  Same sign as OLS: {decision['same_sign_as_ols']}")
    print(f"  PATH:  {decision['path']}")
    print(f"  RULE:  {decision['rule_applied']}")
    print("\n--- All contrasts (spatial model) ---")
    for name, c in primary_effect["all_contrasts"].items():
        p = c.get("p")
        p_s = f"{p:.4g}" if p is not None else "NA"
        print(f"  {name:15} est={c['estimate']:+.4f} se={c.get('std_error')} p={p_s}")


if __name__ == "__main__":
    main()
