"""
Join the smokeless-tobacco (WHO) and HPV 16/18 (IARC) covariates onto the
106-country base panel by ISO-3 code, attach country centroids from Natural
Earth, and write the analytic panel. Missing values are never imputed; join
coverage is reported so that the complete-case sample sizes are explicit.

Reads : data/base_panel.csv, data/geometries/ne_110m_admin_0_countries.shp,
        data/smokeless_tobacco_who.csv, data/hpv_prevalence_iarc.csv
Writes: data/country_panel.{csv,parquet,gpkg}, results/harmonization_report.json
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
GEO_DIR = DATA_DIR / "geometries"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # ---------------- Load primary panel ----------------
    panel = pd.read_csv(DATA_DIR / "base_panel.csv")
    print(f"panel: {len(panel)} countries, cols={list(panel.columns)}")

    # ---------------- WHO smokeless ----------------
    smokeless_csv = DATA_DIR / "smokeless_tobacco_who.csv"
    if smokeless_csv.exists():
        smk = pd.read_csv(smokeless_csv)
        print(f"WHO smokeless: {len(smk)} country rows; merging on iso3")
        panel = panel.merge(smk, on="iso3", how="left")
    else:
        print(f"WARN: {smokeless_csv} missing; smokeless not joined")
        for c in ("smokeless_current_adult_pct", "smokeless_year", "smokeless_sex"):
            panel[c] = pd.NA

    # ---------------- IARC HPV ----------------
    hpv_csv = DATA_DIR / "hpv_prevalence_iarc.csv"
    if hpv_csv.exists():
        hpv = pd.read_csv(hpv_csv)
        # IARC publishes regional fallback estimates when country-specific
        # studies are absent. Values shared by >=3 countries are treated as
        # regional pooled estimates (not country-specific observations).
        # Flag this transparently; downstream uses HPV only where country-specific.
        val_freq = hpv["hpv16_18_normal_cytology_pct"].value_counts()
        shared_vals = set(val_freq[val_freq >= 3].index)
        hpv["hpv_country_specific"] = hpv["hpv16_18_normal_cytology_pct"].apply(
            lambda v: pd.notna(v) and v not in shared_vals
        )
        n_specific = int(hpv["hpv_country_specific"].sum())
        print(
            f"IARC HPV: {len(hpv)} country rows; "
            f"country-specific (unique-value) = {n_specific}; "
            f"regional-fallback (shared-value) = {len(hpv) - n_specific}"
        )
        panel = panel.merge(hpv, on="iso3", how="left")
    else:
        print(f"WARN: {hpv_csv} missing; HPV not joined")
        for c in ("hpv16_18_normal_cytology_pct", "extraction_method", "extraction_notes", "hpv_country_specific"):
            panel[c] = pd.NA

    # ---------------- Natural Earth geometries ----------------
    ne_shp = GEO_DIR / "ne_110m_admin_0_countries.shp"
    ne = gpd.read_file(ne_shp)
    # Natural Earth uses 'ADM0_A3' or 'ISO_A3' depending on version; pick best
    iso_cols_available = [c for c in ("ADM0_A3", "ISO_A3", "SOV_A3") if c in ne.columns]
    iso_col = iso_cols_available[0] if iso_cols_available else None
    print(f"Natural Earth: {len(ne)} features; using iso_col={iso_col}")
    if iso_col is None:
        raise RuntimeError(
            f"Natural Earth shapefile at {ne_shp} has no ADM0_A3/ISO_A3 column"
        )
    ne = ne.rename(columns={iso_col: "iso3"})
    # centroids in EPSG:4326 (lon/lat)
    if ne.crs and ne.crs.to_epsg() != 4326:
        ne = ne.to_crs(4326)
    ne_sub = ne[["iso3", "NAME", "geometry"]].copy()
    ne_sub["centroid_lon"] = ne_sub.geometry.centroid.x
    ne_sub["centroid_lat"] = ne_sub.geometry.centroid.y

    # Validate panel ISO3 coverage against shapefile
    panel_iso = set(panel["iso3"])
    ne_iso = set(ne_sub["iso3"])
    missing_geom = sorted(panel_iso - ne_iso)
    print(f"panel ISO3 missing Natural Earth geometry: {len(missing_geom)} -> {missing_geom[:10]}")

    # Join centroids + geometry onto panel
    panel_geo = panel.merge(
        ne_sub[["iso3", "centroid_lon", "centroid_lat"]], on="iso3", how="left"
    )

    # ---------------- Write outputs ----------------
    out_csv = DATA_DIR / "country_panel.csv"
    out_parq = DATA_DIR / "country_panel.parquet"
    panel_geo.to_csv(out_csv, index=False)
    panel_geo.to_parquet(out_parq, index=False)

    # Also save a GeoDataFrame (parquet) with geometry for mapping
    panel_gdf = ne_sub.merge(panel, on="iso3", how="inner")
    panel_gdf_path = DATA_DIR / "country_panel.gpkg"
    panel_gdf.to_file(panel_gdf_path, driver="GPKG", layer="panel")

    # ---------------- Coverage report ----------------
    report = {
        "n_panel": int(len(panel)),
        "n_smokeless_joined": int(
            panel["smokeless_current_adult_pct"].notna().sum()
        ),
        "n_hpv_joined": int(panel["hpv16_18_normal_cytology_pct"].notna().sum()),
        "n_geometry_missing": len(missing_geom),
        "geometry_missing_iso3": missing_geom,
        "complete_case_primary_model": int(
            panel[
                [
                    "mp_exposure",
                    "lo_cc_asr",
                    "gdp_pc",
                    "urban_pct",
                    "smoking_prev",
                    "alcohol_lpc",
                ]
            ]
            .dropna()
            .shape[0]
        ),
        "complete_case_with_smokeless": int(
            panel[
                [
                    "mp_exposure",
                    "lo_cc_asr",
                    "gdp_pc",
                    "urban_pct",
                    "smoking_prev",
                    "alcohol_lpc",
                    "smokeless_current_adult_pct",
                ]
            ]
            .dropna()
            .shape[0]
        ),
        "complete_case_with_hpv": int(
            panel[
                [
                    "mp_exposure",
                    "lo_cc_asr",
                    "gdp_pc",
                    "urban_pct",
                    "smoking_prev",
                    "alcohol_lpc",
                    "hpv16_18_normal_cytology_pct",
                ]
            ]
            .dropna()
            .shape[0]
        ),
        "complete_case_with_hpv_country_specific": int(
            panel[panel.get("hpv_country_specific", False) == True][
                [
                    "mp_exposure",
                    "lo_cc_asr",
                    "gdp_pc",
                    "urban_pct",
                    "smoking_prev",
                    "alcohol_lpc",
                    "hpv16_18_normal_cytology_pct",
                ]
            ]
            .dropna()
            .shape[0]
        ),
        "complete_case_with_smokeless_and_hpv": int(
            panel[
                [
                    "mp_exposure",
                    "lo_cc_asr",
                    "gdp_pc",
                    "urban_pct",
                    "smoking_prev",
                    "alcohol_lpc",
                    "smokeless_current_adult_pct",
                    "hpv16_18_normal_cytology_pct",
                ]
            ]
            .dropna()
            .shape[0]
        ),
    }
    rp = RESULTS_DIR / "harmonization_report.json"
    rp.write_text(json.dumps(report, indent=2))
    print(f"report -> {rp}")
    for k, v in report.items():
        if isinstance(v, list):
            print(f"  {k}: n={len(v)}")
        else:
            print(f"  {k}: {v}")

    print(f"wrote {out_csv} and {out_parq} and {panel_gdf_path}")


if __name__ == "__main__":
    main()
