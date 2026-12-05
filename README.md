# What Drives U.S. Electric Vehicle Sales? Forecasting Demand Through the 2025 Tax-Credit Shock

BDA 600 Big Data Analytics Capstone, San Diego State University Global Campus, Fall 2026


Abraham H. Cho · Instructors: Dr. Gabriela Fernandez and Dr. Ming-Hsiang Tsou

- **Project website:** https://sdforest12.github.io/ev-capstone/
- **Project video:** https://youtu.be/HJzn_mGteAg

This repository holds the website and everything needed to reproduce the results in the final report.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | The four Python scripts that build the dataset, run the models and draw the figures |
| `data/` | The processed quarterly (63 quarters, 2011 Q1 – 2026 Q3) and monthly datasets |
| `results/` | Every results table in the report: forecasts, accuracy metrics, driver effects, rankings and 2027 scenarios |
| top level | The project website (`index.html` and four figures) |

## Reproducing the results

1. **Download the raw files** into a folder named `raw/`, keeping these file names:

   | File | Source |
   |---|---|
   | `monthly_ev_sales.csv` | Ember, *Monthly EV Sales Data* (full data download): https://ember-energy.org/data/monthly-ev-sales-data |
   | `APU000074714.csv` | FRED, gasoline price: https://fred.stlouisfed.org/series/APU000074714 |
   | `RIFLPBCIANM60NM.csv` | FRED, 60-month new-car loan rate: https://fred.stlouisfed.org/series/RIFLPBCIANM60NM |
   | `UMCSENT.csv` | FRED, consumer sentiment: https://fred.stlouisfed.org/series/UMCSENT |
   | `UNRATE.csv` | FRED, unemployment rate: https://fred.stlouisfed.org/series/UNRATE |
   | `TOTALSA.csv` | FRED, total vehicle sales: https://fred.stlouisfed.org/series/TOTALSA |

   On each FRED page, choose **Download → CSV**. The report used files downloaded on November 24, 2026; later downloads may include revised or newer values.

2. **Run the scripts** from the repository folder:

   ```
   python code/build_dataset.py raw out
   python code/run_models.py out/ev_quarterly_2011_2026.csv results
   python code/make_data_figures.py out/ev_quarterly_2011_2026.csv results
   python code/make_figures.py results out/ev_quarterly_2011_2026.csv results
   ```

   The first script builds the monthly and quarterly datasets, the second fits all eight models and writes the results tables, and the last two draw Figures 1–2 and 3–7. The whole pipeline runs in under a minute.

**Requirements:** Python 3 with pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost and Matplotlib. Random seeds are fixed, so the scripts reproduce every number in the report.

## Data sources and terms

Ember data are published under a CC BY 4.0 license. FRED series are compiled by the Federal Reserve Bank of St. Louis from the U.S. Bureau of Labor Statistics, the Federal Reserve Board, the University of Michigan and the U.S. Bureau of Economic Analysis. The raw source files are not redistributed here; please download them from the links above.
