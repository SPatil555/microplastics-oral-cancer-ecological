"""
Build the three spatial weights matrices used in the analysis, from country
centroids / polygons:

  W1: k-nearest neighbours (k=5), row-standardized   [primary]
  W2: queen contiguity on polygon borders            [sensitivity]
  W3: inverse-distance, 2000 km cap, row-standardized [sensitivity]

Countries with no neighbour under queen contiguity are connected to their
nearest centroid, and the reassignment is recorded in the weights report.

Reads : data/country_panel.gpkg (layer "panel")
Writes: results/W1_knn5.parquet, W2_queen.parquet, W3_invdist.parquet,
        weights_report.json
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal import weights

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260423


def w_to_sparse_df(w: weights.W, iso_order: list[str]) -> pd.DataFrame:
    """Long-form sparse DF: origin_iso3, neighbor_iso3, weight."""
    rows = []
    for i, iso in enumerate(iso_order):
        nbrs = w.neighbors.get(i, [])
        wts = w.weights.get(i, [])
        for j, wt in zip(nbrs, wts):
            rows.append(
                {"origin_iso3": iso, "neighbor_iso3": iso_order[j], "weight": float(wt)}
            )
    return pd.DataFrame(rows)


def main() -> None:
    np.random.seed(SEED)
    gpkg = DATA_DIR / "country_panel.gpkg"
    gdf = gpd.read_file(gpkg, layer="panel")
    # Keep only countries with geometry + mp_exposure + lo_cc_asr
    gdf = gdf.dropna(subset=["mp_exposure", "lo_cc_asr"]).copy()
    # Sort for deterministic ordering
    gdf = gdf.sort_values("iso3").reset_index(drop=True)
    iso_order = gdf["iso3"].tolist()
    n = len(iso_order)
    print(f"building W matrices for n={n} countries")

    # Centroids (lon, lat) for k-NN and inverse-distance on equal-area projection
    # Project to Equal Earth for distance in meters.
    gdf_m = gdf.to_crs("EPSG:8857")
    centroids = gdf_m.geometry.centroid
    coords = np.array([(c.x, c.y) for c in centroids])

    report = {"n_countries": n, "iso_order_sha": None}

    # ---------------- W1: k-NN 5, row-standardized ----------------
    try:
        w1 = weights.KNN.from_array(coords, k=5)
        w1.transform = "r"
        w1_df = w_to_sparse_df(w1, iso_order)
        w1_df.to_parquet(RESULTS_DIR / "W1_knn5.parquet", index=False)
        report["W1_knn5"] = {
            "n_edges": int(len(w1_df)),
            "n_islands": int(len(w1.islands)),
            "n_components": int(w1.n_components),
            "transform": "row-standardized",
        }
        print(f"W1 (k-NN k=5): {len(w1_df)} edges, islands={len(w1.islands)}, components={w1.n_components}")
    except Exception as e:
        report["W1_knn5"] = {"error": str(e)}
        print(f"W1 FAILED: {e}")

    # ---------------- W2: Queen contiguity ----------------
    try:
        w2_raw = weights.Queen.from_dataframe(gdf_m, use_index=False, silence_warnings=True)
        island_reassignments = []
        # Handle islands: give each its nearest centroid neighbor
        if w2_raw.islands:
            print(f"W2 queen islands: {len(w2_raw.islands)} -> reassigning to nearest centroid")
            # Build knn=1 graph for islands
            w_nn = weights.KNN.from_array(coords, k=1)
            for idx in w2_raw.islands:
                nn = w_nn.neighbors[idx][0]
                # Add symmetric edge into neighbor lists
                w2_raw.neighbors[idx] = [nn]
                w2_raw.weights[idx] = [1.0]
                if idx not in w2_raw.neighbors.get(nn, []):
                    w2_raw.neighbors[nn] = list(w2_raw.neighbors.get(nn, [])) + [idx]
                    w2_raw.weights[nn] = list(w2_raw.weights.get(nn, [])) + [1.0]
                island_reassignments.append(
                    {"island_iso3": iso_order[idx], "assigned_to": iso_order[nn]}
                )
            # Rebuild W from updated dicts so internal caches are consistent
            w2 = weights.W(w2_raw.neighbors, w2_raw.weights, silence_warnings=True)
        else:
            w2 = w2_raw
        w2.transform = "r"
        w2_df = w_to_sparse_df(w2, iso_order)
        w2_df.to_parquet(RESULTS_DIR / "W2_queen.parquet", index=False)
        report["W2_queen"] = {
            "n_edges": int(len(w2_df)),
            "n_islands_raw": int(len(w2_raw.islands)),
            "n_components": int(w2.n_components),
            "transform": "row-standardized",
            "island_reassignments": island_reassignments,
        }
        print(f"W2 (queen): {len(w2_df)} edges, components={w2.n_components}")
    except Exception as e:
        report["W2_queen"] = {"error": str(e)}
        print(f"W2 FAILED: {e}")

    # ---------------- W3: Inverse-distance (2000 km cap) ----------------
    try:
        threshold_m = 2000_000  # 2000 km
        w3 = weights.DistanceBand.from_array(
            coords, threshold=threshold_m, binary=False, alpha=-1.0, silence_warnings=True
        )
        # Handle islands by nearest neighbour
        if w3.islands:
            w_nn = weights.KNN.from_array(coords, k=1)
            for idx in w3.islands:
                nn = w_nn.neighbors[idx][0]
                w3.neighbors[idx] = [nn]
                w3.weights[idx] = [1.0]
                if idx not in w3.neighbors.get(nn, []):
                    w3.neighbors[nn] = list(w3.neighbors.get(nn, [])) + [idx]
                    w3.weights[nn] = list(w3.weights.get(nn, [])) + [1.0]
            w3 = weights.W(w3.neighbors, w3.weights, silence_warnings=True)
        w3.transform = "r"
        w3_df = w_to_sparse_df(w3, iso_order)
        w3_df.to_parquet(RESULTS_DIR / "W3_invdist.parquet", index=False)
        report["W3_invdist"] = {
            "n_edges": int(len(w3_df)),
            "n_components": int(w3.n_components),
            "transform": "row-standardized",
            "threshold_km": 2000,
            "alpha": -1.0,
        }
        print(f"W3 (inv-dist, 2000 km): {len(w3_df)} edges, components={w3.n_components}")
    except Exception as e:
        report["W3_invdist"] = {"error": str(e)}
        print(f"W3 FAILED: {e}")

    # Save the country order so the weights line up with the model matrices
    iso_path = RESULTS_DIR / "iso_order.csv"
    pd.DataFrame({"iso3": iso_order}).to_csv(iso_path, index=False)

    rp = RESULTS_DIR / "weights_report.json"
    rp.write_text(json.dumps(report, indent=2))
    print(f"report -> {rp}")


if __name__ == "__main__":
    main()
