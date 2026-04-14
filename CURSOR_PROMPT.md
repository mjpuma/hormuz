# Cursor Agent Prompt — Hormuz Analysis: Replace Synthetic Data with Real Windward Data

## Context
This project analyses the 2026 Strait of Hormuz shipping crisis. The Jupyter notebook
`HormuzAnalysis.ipynb` currently generates Panel A of Figure 1 (daily vessel transit counts)
using a synthetic fallback function `_calibrated_synthetic()` because the IMF PortWatch API
has no data for the 2026 crisis window. We now have a scraper that pulls real, citable daily
counts from Windward AI's public blog. Your job is to run the scraper, then correct the notebook.

---

## Step 1 — Environment setup

```bash
pip install requests beautifulsoup4 pandas numpy matplotlib
```

---

## Step 2 — Run the scraper

```bash
python scrape_windward_hormuz.py
```

This will produce two files:
- `hormuz_transit_observed.csv` — the real daily data
- `hormuz_transit_observed.py` — a drop-in replacement function for the notebook

**If any days come back with `confidence=no_page`:** that means Windward had no blog post
for that date. Do NOT fill these with synthetic data. Instead, leave them as `NaN` and let
`pd.Series.interpolate(method="linear")` fill them — which `build_observed_transit()` already
does. This is statistically honest interpolation between real anchors, not modelling.

---

## Step 3 — Verify the CSV before touching the notebook

Print a quick sanity check:

```python
import pandas as pd
df = pd.read_csv("hormuz_transit_observed.csv")
print(df[["date","total","confidence","url"]].to_string())
print(f"\nRecovered: {df['total'].notna().sum()}/{len(df)} days")
print(f"Pre-crisis baseline should be ~115 (PortWatch)")
print(f"Crisis floor should be 2-5 vessels/day (Windward, early March)")
print(f"Apr 12 should be ~22 vessels (Windward confirmed)")
```

Flag any anomalies (e.g. total > 200, or total == 0 for a non-closure day) before proceeding.

---

## Step 4 — Correct the notebook (or convert to .py — see note below)

Open `HormuzAnalysis.ipynb`. Make the following targeted changes:

### 4a. Add a new cell immediately after the imports cell (Cell 2)

Insert this at the top of the data-loading section:

```python
# CELL: Load observed Windward transit data
# Source: Windward AI daily maritime intelligence, windward.ai/blog
# Scraped: [today's date]

from hormuz_transit_observed import build_observed_transit
```

### 4b. In Cell 8 (the "FETCH ALL DATA" cell), replace:

```python
print("\n📡 PortWatch Hormuz transit…")
hormuz_df = pw.fetch_daily(ANALYSIS_START.strftime("%Y-%m-%d"), TODAY.strftime("%Y-%m-%d"))
```

With:

```python
print("\n📡 Loading observed Windward AI transit data…")
hormuz_df = build_observed_transit(
    start=ANALYSIS_START.strftime("%Y-%m-%d"),
    end=TODAY.strftime("%Y-%m-%d")
)
observed_dates = hormuz_df.attrs.get("observed_dates", [])
print(f"   ✅ {len(observed_dates)} days with real Windward counts")
print(f"   ℹ️  Remaining days: linear interpolation between anchors")
Prov.set("Transit/Hormuz",
    f"Windward AI daily intelligence (AIS lower bound) | "
    f"{len(observed_dates)} observed days | gaps linearly interpolated | "
    f"windward.ai/blog"
)
```

### 4c. In Cell 9 (Figure 1 — the plot), update the Panel A source annotation

Find the line that sets the source text at the bottom of the plot. It will look like:

```python
ax1.text(..., "Source: IMF PortWatch (ArcGIS) | Calibrated synthetic | ...")
```

Replace it with:

```python
ax1.text(
    ANALYSIS_START + timedelta(days=2), 2,
    f"Source: Windward AI daily intelligence (AIS lower bound, {len(observed_dates)} observed days) | "
    f"Pre-crisis: PortWatch/UNCTAD baseline ~115/day | "
    f"Crisis gaps: linear interpolation between verified anchors",
    fontsize=6.5, color="#555555", style="italic"
)
```

### 4d. Update the figure title source tag

Find the `fig.suptitle(...)` call and update the subtitle line from:

```
"Columbia University | Puma Lab | PortWatch + FRED | April 14, 2026"
```

To:

```
"Columbia University | Puma Lab | Windward AI + FRED | April 14, 2026"
```

### 4e. Add observed-point markers to Panel A

After the main `ax1.plot(...)` line in Cell 9, add scatter markers so the real
data points are visually distinguishable from interpolated ones:

```python
# Mark real Windward-observed days with dots
obs_mask = hormuz_df["date"].dt.date.astype(str).isin(observed_dates)
ax1.scatter(
    hormuz_df.loc[obs_mask, "date"],
    hormuz_df.loc[obs_mask, "transit_vessels"],
    color=PAL["hormuz"], s=18, zorder=7, alpha=0.85,
    label="Windward observed"
)
```

---

## Step 5 — Re-run the notebook and verify output

Run all cells. Check:
- [ ] Provenance report shows "Windward AI daily intelligence" for Transit/Hormuz
- [ ] Panel A curve has visible scatter dots on observed days
- [ ] Source annotation at bottom of Panel A no longer says "Calibrated synthetic"
- [ ] The drop annotation (currently "↓ 84% vs baseline") updates automatically
      from real data — it should still read ~84–95% depending on which days were recovered
- [ ] Save the figure to `hormuz_output/fig1_science_figure_transit_fertilizer.png`

---

## Optional: Convert notebook to Python scripts

If you prefer `.py` files over Jupyter, run:

```bash
pip install nbconvert
jupyter nbconvert --to script HormuzAnalysis.ipynb --output HormuzAnalysis
```

This produces `HormuzAnalysis.py`. Then refactor into three clean scripts:

| File | Contents |
|------|----------|
| `hormuz_config.py` | All date anchors, color palette, constants |
| `hormuz_data.py` | All data-fetching functions incl. `build_observed_transit()` |
| `hormuz_figures.py` | All 10 figure-generation functions |
| `run_analysis.py` | Main entry point — calls data then figures |

Run the full analysis with:
```bash
python run_analysis.py
```

This is cleaner for version control, easier to test, and simpler to update
when new Windward daily reports are published.

---

## What NOT to change

- Do NOT modify the fertilizer/urea series (Panel B). Those anchor points are
  from real CSIS/CNBC/Carnegie publications and the interpolation is appropriate
  given no daily commodity price series exists for the crisis window. The caption
  already discloses this correctly.
- Do NOT change any figure except fig1. The other 9 figures do not use the transit
  time series directly.
- Do NOT change the country vulnerability data (Cell 6) — those are documented
  figures from FAO/IFPRI and are not affected by this fix.
