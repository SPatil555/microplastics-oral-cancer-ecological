"""
Acquire the two additional country-level covariates used in the spatial
sensitivity analysis, from open-access sources only:

  * WHO Global Health Observatory (Adult_curr_smokeless): current smokeless
    tobacco prevalence among adults (%), latest available year <= 2022, used
    as a proxy for areca-nut / betel-quid chewing. JSON OData API.
        https://www.who.int/data/gho

  * ICO/IARC HPV Information Centre: per-country HPV report PDFs, from which we
    read the prevalence of HPV16 and/or HPV18 among women with normal cytology
    ("Key Statistics", page 4 of each country report).
        https://hpvcentre.net/

Values are read directly from the published sources; nothing is imputed or
simulated. Each downloaded artefact is written with a sibling .provenance.json
recording its URL, access date, license and SHA-256.

Reads : data/base_panel.csv (for the country list)
Writes: data/source_downloads/  (raw downloads + provenance sidecars)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pdfplumber
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "source_downloads"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ACCESS_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
HEADERS = {
    "User-Agent": (
        "MP-LOCC/1.0 (Academic research; "
        "corresponding author: spatil@roseman.edu)"
    )
}


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_str: str,
    doi_or_citation: str,
    variables: list[str],
    extras: dict | None = None,
) -> Path:
    prov = {
        "source_name": source_name,
        "source_url": source_url,
        "access_date": ACCESS_DATE,
        "license": license_str,
        "doi_or_citation": doi_or_citation,
        "variables_extracted": variables,
        "sha256": sha256_of(file_path),
        "file_size_bytes": file_path.stat().st_size,
    }
    if extras:
        prov.update(extras)
    prov_path = file_path.with_suffix(file_path.suffix + ".provenance.json")
    prov_path.write_text(json.dumps(prov, indent=2))
    return prov_path


def download(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download URL to dest; caller handles retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
    return dest


# ---------------------------------------------------------------------------
# Source 1: WHO GHO — Adult_curr_smokeless
# ---------------------------------------------------------------------------
def fetch_who_smokeless() -> Path:
    """
    WHO GHO OData API — Adult_curr_smokeless.
    Returns path to smokeless_tobacco.csv (one row per country, both sexes,
    most recent year <= 2022).
    """
    out_dir = DATA_DIR / "who_gho"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://ghoapi.azureedge.net/api/Adult_curr_smokeless"
    print(f"WHO GHO smokeless -> {url}")
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    payload = r.json()

    # Archive raw JSON
    raw_json = out_dir / "smokeless_tobacco.json"
    raw_json.write_text(json.dumps(payload, indent=2))
    write_provenance(
        raw_json,
        source_name="WHO Global Health Observatory (GHO)",
        source_url=url,
        license_str="CC BY-NC-SA 3.0 IGO",
        doi_or_citation=(
            "World Health Organization. WHO Global Health Observatory (GHO) - "
            "Adult_curr_smokeless: Prevalence of current smokeless tobacco use "
            f"among adults (%). Accessed {ACCESS_DATE}."
        ),
        variables=["smokeless_current_adult_pct"],
    )

    # Reduce to per-country latest-year BTSX (both sexes) values
    rows = payload["value"]
    df = pd.DataFrame(rows)
    df = df[df["NumericValue"].notna()]
    df = df[df["TimeDim"] <= 2022]

    # Prefer BTSX (both sexes) where available, else average MLE+FMLE for that year
    def pick_best(g: pd.DataFrame) -> pd.Series:
        btsx = g[g["Dim1"] == "SEX_BTSX"]
        if len(btsx):
            row = btsx.sort_values("TimeDim", ascending=False).iloc[0]
            return pd.Series(
                {
                    "iso3": row["SpatialDim"],
                    "smokeless_current_adult_pct": float(row["NumericValue"]),
                    "smokeless_year": int(row["TimeDim"]),
                    "smokeless_sex": "BTSX",
                }
            )
        # derive pooled from MLE + FMLE of same year
        by_year = (
            g.groupby("TimeDim")
            .agg(
                n_sex=("Dim1", "nunique"),
                val_mean=("NumericValue", "mean"),
            )
            .reset_index()
        )
        best = by_year[by_year["n_sex"] >= 2]
        if len(best):
            row = best.sort_values("TimeDim", ascending=False).iloc[0]
            return pd.Series(
                {
                    "iso3": g["SpatialDim"].iloc[0],
                    "smokeless_current_adult_pct": float(row["val_mean"]),
                    "smokeless_year": int(row["TimeDim"]),
                    "smokeless_sex": "MLE+FMLE_mean",
                }
            )
        row = g.sort_values("TimeDim", ascending=False).iloc[0]
        return pd.Series(
            {
                "iso3": row["SpatialDim"],
                "smokeless_current_adult_pct": float(row["NumericValue"]),
                "smokeless_year": int(row["TimeDim"]),
                "smokeless_sex": row["Dim1"],
            }
        )

    per_country = (
        df.groupby("SpatialDim", group_keys=False).apply(pick_best).reset_index(drop=True)
    )
    out_csv = out_dir / "smokeless_tobacco.csv"
    per_country.to_csv(out_csv, index=False)
    print(f"  -> wrote {out_csv} with {len(per_country)} countries")
    write_provenance(
        out_csv,
        source_name="WHO Global Health Observatory (GHO) — processed",
        source_url=url,
        license_str="CC BY-NC-SA 3.0 IGO",
        doi_or_citation=(
            "WHO GHO Adult_curr_smokeless (prevalence of current smokeless "
            f"tobacco use among adults, %). Latest available year per country "
            f"≤ 2022. Accessed {ACCESS_DATE}."
        ),
        variables=["iso3", "smokeless_current_adult_pct", "smokeless_year", "smokeless_sex"],
    )
    return out_csv


# ---------------------------------------------------------------------------
# Source 2: IARC/ICO HPV Information Centre — per-country PDFs
# ---------------------------------------------------------------------------
HPV_PDF_BASE = "https://hpvcentre.net/statistics/reports"


def fetch_one_iarc_pdf(iso3: str, out_dir: Path) -> tuple[str, Path | None, str]:
    """Download a single country PDF. Returns (iso3, path or None, status)."""
    url = f"{HPV_PDF_BASE}/{iso3}.pdf"
    dest = out_dir / f"{iso3}.pdf"
    if dest.exists() and dest.stat().st_size > 100_000:
        return iso3, dest, "cached"
    try:
        download(url, dest, timeout=120)
        return iso3, dest, "downloaded"
    except Exception as e:
        return iso3, None, f"err:{e}"


# Regex pulls "Prevalence (%) of HPV16 and/or HPV18 among women with: Normal cytology X.X"
HPV_PATTERNS = [
    re.compile(r"Normal\s*cytology\s+([\d.]+)", re.IGNORECASE),
    re.compile(r"Normalcytology\s*([\d.]+)", re.IGNORECASE),
]


def extract_hpv_prevalence(pdf_path: Path) -> dict:
    """
    Extract HPV 16/18 prevalence among women with normal cytology from page 4.
    Returns {'hpv16_18_normal_cytology_pct': float|None, 'method': str, 'notes': str}.
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if len(pdf.pages) < 4:
                return {"hpv16_18_normal_cytology_pct": None, "method": "no-page-4", "notes": f"pages={len(pdf.pages)}"}
            # Try page 4 first (index 3), then page 5 as fallback
            for page_idx in (3, 4):
                if page_idx >= len(pdf.pages):
                    continue
                text = pdf.pages[page_idx].extract_text() or ""
                # First require context — must mention HPV16 and HPV18
                if not re.search(r"HPV\s*16.*?HPV\s*18", text, re.IGNORECASE | re.DOTALL):
                    continue
                for pat in HPV_PATTERNS:
                    m = pat.search(text)
                    if m:
                        try:
                            val = float(m.group(1))
                            # sanity check 0..100
                            if 0 <= val <= 100:
                                return {
                                    "hpv16_18_normal_cytology_pct": val,
                                    "method": f"page-{page_idx + 1}-regex",
                                    "notes": "",
                                }
                        except ValueError:
                            continue
            return {"hpv16_18_normal_cytology_pct": None, "method": "no-match", "notes": ""}
    except Exception as e:
        return {"hpv16_18_normal_cytology_pct": None, "method": "error", "notes": str(e)[:200]}


def fetch_iarc_hpv(iso_list: list[str]) -> Path:
    out_dir = DATA_DIR / "iarc_hpv"
    pdf_dir = out_dir / "country_pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # Also grab the world summary for archival reference
    world_pdf = out_dir / "XWX.pdf"
    if not world_pdf.exists():
        try:
            print("IARC world summary -> XWX.pdf")
            download(f"{HPV_PDF_BASE}/XWX.pdf", world_pdf, timeout=180)
            write_provenance(
                world_pdf,
                source_name="IARC/ICO HPV Information Centre",
                source_url=f"{HPV_PDF_BASE}/XWX.pdf",
                license_str="IARC/ICO HPV Information Centre terms — free for non-commercial scientific use with citation",
                doi_or_citation=(
                    "Bruni L, Albero G, Serrano B, et al. ICO/IARC Information "
                    "Centre on HPV and Cancer (HPV Information Centre). Human "
                    f"Papillomavirus and Related Diseases Report. World Summary. "
                    f"Accessed {ACCESS_DATE}."
                ),
                variables=["archival_reference_only"],
            )
        except Exception as e:
            print(f"  world PDF failed: {e}")

    # Parallel download of per-country PDFs
    print(f"IARC per-country PDFs: downloading {len(iso_list)} (parallel=6)")
    statuses = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch_one_iarc_pdf, iso, pdf_dir): iso for iso in iso_list}
        for i, fut in enumerate(as_completed(futures), start=1):
            iso, path, status = fut.result()
            statuses[iso] = (path, status)
            if i % 10 == 0 or i == len(iso_list):
                ok = sum(1 for p, s in statuses.values() if p is not None)
                print(f"  progress {i}/{len(iso_list)} (ok={ok})")

    # Extract HPV values
    print("IARC PDFs: extracting HPV 16/18 prevalence")
    rows = []
    for iso, (path, status) in statuses.items():
        if path is None:
            rows.append(
                {
                    "iso3": iso,
                    "hpv16_18_normal_cytology_pct": None,
                    "extraction_method": "pdf-unavailable",
                    "extraction_notes": status,
                }
            )
            continue
        ex = extract_hpv_prevalence(path)
        rows.append(
            {
                "iso3": iso,
                "hpv16_18_normal_cytology_pct": ex["hpv16_18_normal_cytology_pct"],
                "extraction_method": ex["method"],
                "extraction_notes": ex["notes"],
            }
        )

    hpv_df = pd.DataFrame(rows)
    hpv_csv = out_dir / "hpv_extracted.csv"
    hpv_df.to_csv(hpv_csv, index=False)
    n_valid = hpv_df["hpv16_18_normal_cytology_pct"].notna().sum()
    print(f"  -> wrote {hpv_csv} ({n_valid}/{len(hpv_df)} extractions successful)")

    write_provenance(
        hpv_csv,
        source_name="IARC/ICO HPV Information Centre — extracted",
        source_url=HPV_PDF_BASE,
        license_str="IARC/ICO HPV Information Centre terms — free for non-commercial scientific use with citation",
        doi_or_citation=(
            "Bruni L, Albero G, Serrano B, et al. ICO/IARC Information Centre "
            "on HPV and Cancer (HPV Information Centre). Human Papillomavirus "
            "and Related Diseases Report. Per-country HPV16/18 prevalence among "
            f"women with normal cytology, extracted {ACCESS_DATE} from PDFs at "
            f"{HPV_PDF_BASE}/<ISO3>.pdf."
        ),
        variables=["iso3", "hpv16_18_normal_cytology_pct", "extraction_method"],
        extras={
            "n_countries_requested": len(iso_list),
            "n_extraction_success": int(n_valid),
            "extraction_procedure": (
                "Open PDF, scan page 4 (fallback page 5) for a block mentioning "
                "both 'HPV 16' and 'HPV 18'; regex 'Normal cytology\\s+(\\d+.\\d+)' "
                "(with tolerance for missing spaces); sanity-filter 0..100."
            ),
        },
    )
    return hpv_csv


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"access date    = {ACCESS_DATE}")
    print(f"download dir   = {DATA_DIR}")

    # Panel ISO codes drive which HPV PDFs to fetch
    panel = pd.read_csv(ROOT / "data" / "base_panel.csv")
    iso_list = sorted(panel["iso3"].dropna().unique().tolist())
    print(f"panel has {len(iso_list)} countries")

    fetch_who_smokeless()
    fetch_iarc_hpv(iso_list)

    print("done.")


if __name__ == "__main__":
    main()
