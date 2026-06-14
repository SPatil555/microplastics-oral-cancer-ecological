# Dietary microplastic exposure and lip/oral cavity cancer: analysis code and data

This repository contains the data and the Python code for a country-level
ecological study of the association between estimated dietary microplastic (MP)
exposure and age-standardized lip and oral cavity cancer (LOCC) incidence.

The headline result is a spatial sensitivity analysis. A microplastic effect is
visible in an ordinary least squares (OLS) spline model, but once spatial
structure is accounted for with a spatial lag model it is no longer
distinguishable from zero, so we report the country-level association as
hypothesis-generating rather than causal.

## Requirements

Python 3.12. Install the dependencies into a fresh virtual environment:

```
python -m venv .venv
.venv/Scripts/activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

The geospatial packages (geopandas, cartopy, pysal) are easiest to install on
Python 3.12; very new Python releases sometimes lack wheels for them.

## Layout

```
code/    analysis scripts (see run order below)
data/    harmonised analytic panel + the inputs it is built from
results/ model outputs written by the scripts (JSON / CSV)
figures/ figure TIFFs (created by figures.py; git-ignored)
```

Key data files:

- `data/country_panel.csv` / `.parquet` / `.gpkg` — the analytic panel
  (106 countries; the `.gpkg` carries country geometries and centroids).
- `data/base_panel.csv` — the study panel before the HPV / smokeless-tobacco
  covariates were joined.
- `data/hpv_prevalence_iarc.csv`, `data/smokeless_tobacco_who.csv` — the two
  covariates added for the spatial sensitivity analysis.
- `data/geometries/` — Natural Earth 1:110m country polygons.
- `data/data_provenance.csv` — source, year, coverage, URL, licence and
  citation for every variable.
- `data/provenance/*.provenance.json` — machine-readable provenance for the
  downloaded covariates (URL, access date, licence, SHA-256).

## Running the analysis

Most users can start from `data/country_panel.parquet` and run steps 3–7. The
analytic panel is already provided, so steps 1–2 (which re-download and
re-assemble the inputs) are only needed to rebuild it from scratch.

```
# 1. (optional) re-download the WHO and IARC covariates
python code/fetch_data.py

# 2. (optional) rebuild the analytic panel from the base panel + covariates
python code/harmonize.py

# 3. build the spatial weights matrices
python code/spatial_weights.py

# 4. OLS, Moran's I, LM tests, spatial lag / error / Durbin models, decision rule
python code/spatial_models.py

# 5. sensitivity analyses (alternative weights, HPV and smokeless subgroups)
python code/sensitivity.py

# 6. figures
python code/figures.py

# 7. data provenance table
python code/tables.py
```

Run the scripts from the repository root (e.g. `python code/spatial_models.py`).
A fixed random seed (20260423) is set in every script that uses randomness, so
the Moran's I permutation p-values and the permutation test are reproducible.

## What the analysis does

`spatial_models.py` fits the adjusted OLS model
(`log(LOCC ASR) ~ restricted cubic spline of MP exposure + smoking + alcohol +
log GDP per capita + urbanisation`), computes Moran's I on the residuals under
k-nearest-neighbour weights, runs Anselin's classical and robust Lagrange
multiplier tests, and selects a spatial lag (SLM) or spatial error (SEM) model
by Anselin's rule. A spatial Durbin model is fitted as a robustness check, and
Moran's I is recomputed on the spatial residuals. A three-path decision rule on
the p90-vs-p10 microplastic contrast determines whether the effect is reported
as a primary finding, as hypothesis-generating, or as null. The decision rule
and model-selection criteria are fixed before the spatial models are fitted.

With the provided data the robust LM-lag test is significant, an SLM is chosen,
the residual spatial autocorrelation is absorbed, and the microplastic contrast
is not significant — so the decision rule reports a null / hypothesis-generating
result.

## Data sources

All sources are public. Full details, including the licence of each variable,
are in `data/data_provenance.csv`. The main sources are GLOBOCAN/IARC (cancer
incidence), the WHO Global Health Observatory (smoking and smokeless tobacco),
the World Bank (alcohol, GDP, urbanisation), FAOSTAT (fish/seafood supply), the
ICO/IARC HPV Information Centre (HPV 16/18 prevalence), Natural Earth (country
geometries), and the cited literature for the dietary microplastic exposure
estimates.

## Licence

Code (the `code/` directory) is released under the MIT licence (see `LICENSE`).
The data are redistributed under CC BY-NC-SA 4.0 (see `LICENSE-data.txt`),
because several upstream sources carry non-commercial / share-alike terms.
Please cite the original data sources listed in `data/data_provenance.csv`.

## Citation

See `CITATION.cff`. Please cite both this repository and the associated article.
