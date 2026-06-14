"""
Compile the data-provenance table from the .provenance.json sidecars (for the
sources acquired here) plus static rows for the pre-existing study variables.
Writing the table from the sidecars keeps the in-text provenance consistent
with the archived raw data.

Reads : data/provenance/*.provenance.json
Writes: data/data_provenance.csv, data/data_provenance.xlsx
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROVENANCE_DIR = DATA_DIR / "provenance"

ACCESS_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def row(variable, org, dataset, years, coverage, url, license_str, accessed, citation=""):
    return {
        "Variable": variable,
        "Source organization": org,
        "Dataset / publication": dataset,
        "Year(s) used": years,
        "Coverage (n countries)": coverage,
        "URL": url,
        "License": license_str,
        "Accessed": accessed,
        "Citation": citation,
    }


def main() -> None:
    rows = []

    # Study variables carried over from the base panel
    rows.append(row(
        "LOCC age-standardized incidence",
        "WHO / IARC",
        "GLOBOCAN (cancer incidence)",
        "2020",
        "106 (all)",
        "https://gco.iarc.fr/today",
        "CC BY-NC-SA 3.0 IGO",
        "Nov 2025",
        "Sung H, Ferlay J, Siegel RL, et al. CA Cancer J Clin. 2021;71(3):209-249.",
    ))
    rows.append(row(
        "Dietary microplastic exposure",
        "Compiled from published estimates",
        "Senathirajah et al. 2021 / Cox et al. 2019",
        "2020 (anchor)",
        "106 (all)",
        "Compiled from the cited source papers",
        "Non-exclusive academic reuse (see source papers)",
        "Nov 2025",
        "Senathirajah K, et al. J Hazard Mater. 2021;404:124004.",
    ))
    rows.append(row(
        "Adult smoking prevalence",
        "WHO",
        "WHO Global Health Observatory — tobacco use (age-standardized)",
        "2020",
        "106 (all)",
        "https://ghoapi.azureedge.net/api/M_Est_smk_curr_std",
        "CC BY-NC-SA 3.0 IGO",
        "Nov 2025",
        "WHO Global Report on Trends in Prevalence of Tobacco Use 2000-2025.",
    ))
    rows.append(row(
        "Per-capita alcohol consumption",
        "World Bank / WHO",
        "Alcohol consumption (L pure alcohol per capita, 15+)",
        "2019-2020",
        "106 (all)",
        "https://data.worldbank.org/indicator/SH.ALC.PCAP.LI",
        "CC BY 4.0",
        "Nov 2025",
        "World Bank/WHO Global Information System on Alcohol and Health.",
    ))
    rows.append(row(
        "GDP per capita (log)",
        "World Bank",
        "GDP per capita, current US$",
        "2020",
        "106 (all)",
        "https://data.worldbank.org/indicator/NY.GDP.PCAP.CD",
        "CC BY 4.0",
        "Nov 2025",
        "World Bank. World Development Indicators.",
    ))
    rows.append(row(
        "Urbanization (% urban pop.)",
        "World Bank",
        "Urban population (% of total)",
        "2020",
        "106 (all)",
        "https://data.worldbank.org/indicator/SP.URB.TOTL.IN.ZS",
        "CC BY 4.0",
        "Nov 2025",
        "World Bank. World Development Indicators.",
    ))
    rows.append(row(
        "Fish & seafood supply (per-capita)",
        "FAO",
        "FAOSTAT Food Balance Sheets — fish/seafood supply",
        "2018-2022",
        "Partial",
        "https://www.fao.org/faostat/en/#data/FBS",
        "CC BY-NC-SA 3.0 IGO",
        "Nov 2025",
        "FAO. FAOSTAT Statistical Database.",
    ))
    rows.append(row(
        "Country geometries (W matrix)",
        "Natural Earth",
        "Natural Earth 1:110m admin_0_countries shapefile",
        "2022 release",
        "177 (177 in shapefile; 103/106 match panel)",
        "https://www.naturalearthdata.com/",
        "Public Domain",
        "Nov 2025",
        "Natural Earth. Free vector and raster map data.",
    ))

    # Rows for the two covariates acquired here, read from the provenance sidecars
    smokeless_added = False
    hpv_added = False
    for pf in PROVENANCE_DIR.rglob("*.provenance.json"):
        try:
            prov = json.loads(pf.read_text())
            source = prov.get("source_name", "")
            path_str = str(pf).lower()
            if "smokeless" in path_str and not smokeless_added:
                rows.append(row(
                    "Smokeless tobacco prevalence (Adult, current)",
                    "WHO",
                    "WHO GHO — Adult_curr_smokeless",
                    "1999-2022 (latest-available per country)",
                    "112 total / 61 joined to panel",
                    prov["source_url"],
                    prov["license"],
                    prov["access_date"],
                    prov["doi_or_citation"],
                ))
                smokeless_added = True
            elif "hpv" in path_str and not hpv_added:
                rows.append(row(
                    "HPV 16/18 prevalence among women with normal cytology",
                    "IARC / ICO",
                    "ICO/IARC HPV Information Centre — country reports",
                    "varies (IARC pooled; 2023 release)",
                    "106 extracted (45 country-specific / 61 regional fallback)",
                    prov["source_url"],
                    prov["license"],
                    prov["access_date"],
                    prov["doi_or_citation"],
                ))
                hpv_added = True
        except Exception as e:
            print(f"WARN: could not read {pf}: {e}")

    df = pd.DataFrame(rows)
    xlsx = DATA_DIR / "data_provenance.xlsx"
    csv = DATA_DIR / "data_provenance.csv"
    df.to_csv(csv, index=False)
    # XLSX with basic formatting
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Table 1", index=False)
        ws = writer.sheets["Table 1"]
        for i, col in enumerate(df.columns):
            max_len = max(df[col].astype(str).str.len().max(), len(col))
            ws.column_dimensions[ws.cell(row=1, column=i + 1).column_letter].width = min(max_len + 2, 60)
        # Bold header
        from openpyxl.styles import Font, PatternFill
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="2E6FAA", end_color="2E6FAA", fill_type="solid")
    print(f"wrote {csv}")
    print(f"wrote {xlsx}")
    print(f"{len(df)} rows")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
