# FinSen Financial Sentiment & S&P 500 Market Movement

A clean, modular, end-to-end portfolio project analyzing **15,534 US financial news articles** (`2007-06-04` to `2023-07-16`) alongside daily S&P 500 (`^GSPC`) returns — covering data hygiene, FinBERT NLP scoring (with offline fallback), causal market alignment, SQL Server analytics views, baseline return-direction modeling, and a 2-page BI dashboard spec.

---

## Project Structure

```text
.
├── src/
│   ├── prep_finsen.py                  # Merge, dedup, DD/MM/YYYY parsing, content cleaning
│   └── sentiment_and_market.py         # FinBERT scoring, ^GSPC alignment, correlations & baselines
├── sql/
│   └── 01_finsen_schema_and_views.sql  # T-SQL DDL & analytical views (category/tag lift & regimes)
├── dashboard/
│   └── dashboard_spec.md               # Concise 2-page Tableau / Power BI design specification
├── notebooks/
│   └── finsen_summary.ipynb            # Live EDA, regime, correlation & baseline modeling summary
├── data/
│   ├── raw/                            # Place raw FinSen CSVs (and optional sp500.csv fallback) here
│   └── processed/                      # Pipeline outputs (finsen_clean.csv, daily_sentiment_sp500.csv)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Dataset Schema

**Source Files** (15,534 rows | `2007-06-04` to `2023-07-16` | **12 categories** | **144 tags**):

| File | Columns |
|---|---|
| `FinSen_US_Categorized_Timestamp.csv` | `Title`, `Tag`, `Time` (`DD/MM/YYYY`), `Content` |
| `FinSen_US_Categorized.csv` | `Title`, `Tag`, `Content`, `Category` |

**Key raw-data hygiene issues handled in `src/prep_finsen.py`:**
- Duplicate checks on both full rows and merge keys `['Title', 'Tag', 'Content']` before a validated 1:1 merge.
- Mixed single-/double-digit day-first dates (`4/06/2007`, `16/07/2023`) parsed into `article_date`, `year`, `month`, and `day_of_week`.
- Embedded newlines and non-breaking spaces (`\xa0`) normalized inside `Content`.
- Repeated `Title` prefix and leading region/tag headers (e.g., `United States <Tag>`) stripped cleanly.
- Trailing scraper artifacts removed: relative `N days ago` strings (including glued price cases like `483.243 days ago` → `483.24`) and trailing ISO-8601 timestamps on older 2007-era rows.

**Processed Outputs:**
- `data/processed/finsen_clean.csv`: `article_id`, `title`, `tag`, `category`, `time_raw`, `article_date`, `year`, `month`, `day_of_week`, `content_clean`, `char_count`, `word_count`.
- `data/processed/daily_sentiment_sp500.csv`: trading-day grain (`trading_date`) with `article_count`, `mean_sentiment`, `sentiment_std`, `positive_share`, `neutral_share`, `negative_share`, causal rolling/lag features, `sp500_*` OHLCV, `ret_t`, `ret_t_plus_1`, `direction_t_plus_1`, `macro_regime`, and `sentiment_backend`.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["FinSen_US_Categorized_Timestamp.csv"] --> C["src/prep_finsen.py"]
    B["FinSen_US_Categorized.csv"] --> C
    C --> D["data/processed/finsen_clean.csv"]
    D --> E["src/sentiment_and_market.py"]
    F["yfinance (^GSPC) / local sp500.csv"] --> E
    E --> G["data/processed/daily_sentiment_sp500.csv"]
    D --> H["sql/01_finsen_schema_and_views.sql (T-SQL)"]
    G --> H
    H --> I["vw_category_sentiment_returns & vw_regime_sentiment"]
    I --> J["2-Page Tableau / Power BI Dashboard"]
```

---

## Modeling & Anti-Look-Ahead Notes

1. **Forward Trading-Day Mapping:** Weekend and market-holiday articles are mapped **forward** to the next available `^GSPC` trading session (`numpy.searchsorted(..., side="left")`) before daily aggregation so news is never attributed to a prior trading day.
2. **Strict Target Separation:** Features use only information available on or before trading day `t` (`mean_sentiment`, `article_count`, `positive_share`, `negative_share`, causal rolling averages `sentiment_ma_5d` / `sentiment_ma_20d`, `sentiment_lag_1d`, `sentiment_delta_1d`, `article_count_ma_5d`, `ret_t`, `ret_t_lag_1d`, `vol_5d`). Only `ret_t_plus_1` and `direction_t_plus_1` use `shift(-1)`.
3. **Chronological Train / Test Split:** Models train strictly on **pre-2020** (`trading_date < 2020-01-01`) and evaluate out-of-sample on **2020+** (`trading_date >= 2020-01-01`) — no random shuffling.
4. **Leak-Free Preprocessing:** `StandardScaler` is fit strictly inside a scikit-learn `Pipeline` on the training split.
5. **Baselines & Honest Benchmarking:** Evaluates **Logistic Regression** (`class_weight="balanced"`) and **GradientBoostingClassifier** alongside the majority-class accuracy baseline, reporting Accuracy, Balanced Accuracy, Precision, Recall, F1, and ROC-AUC.
6. **Offline Resilience:** `src/sentiment_and_market.py` defaults to `ProsusAI/finbert` and falls back cleanly to a deterministic financial-lexicon scorer (with negation handling) if `transformers`/`torch` are unavailable or Hugging Face cannot be reached. The `sentiment_backend` column records which scorer ran.

---

## SQL Analytics Layer (`sql/01_finsen_schema_and_views.sql`)

Targets **Microsoft SQL Server (T-SQL)**:
- `dbo.staging_finsen_news` — Cleaned article-level table with indexes on `article_date` and `(category, tag)`.
- `dbo.fact_daily_sentiment_market` — Trading-day fact table joining aggregated sentiment and `^GSPC` returns.
- `dbo.vw_category_sentiment_returns` — Aggregates sentiment, active trading days, `ret_t` / `ret_t_plus_1` (bps), return lift vs. unconditional S&P 500 baseline, hit rate, and Pearson correlation across the **12 categories** and **144 tags**.
- `dbo.vw_regime_sentiment` — Compares the **2008 Financial Crisis** (`2007-12-01`–`2009-06-30`), **2020 COVID Shock** (`2020-02-01`–`2020-12-31`), **2022 Rate/Inflation Cycle** (`2022-01-01`–`2022-12-31`), and **Other / Normal Expansion**.

---

## Dashboard Guide

See [dashboard/dashboard_spec.md](dashboard/dashboard_spec.md) for the full 2-page Tableau / Power BI wireframe:
- **Page 1:** S&P 500 vs. rolling sentiment dual-axis trend, 5 KPI cards, regime bands, article volume strip, and `Category` / `Tag` / `Year` filters.
- **Page 2:** Category return lift vs. market baseline (`vw_category_sentiment_returns`), monthly sentiment heatmap (`2007–2023 × Jan–Dec`), and Tag signal-vs-lift scatter plot.

---

## Local Run Instructions

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # macOS/Linux:        source .venv/bin/activate
   pip install pandas numpy scikit-learn yfinance transformers torch
   ```
   *(If running offline without GPU/Hugging Face access, only `pandas numpy scikit-learn` are required when paired with `--backend lexicon` and `--sp500-csv`.)*

2. **Place the raw CSV files in `data/raw/`** (or pass `--raw-dir`):
   - `data/raw/FinSen_US_Categorized_Timestamp.csv`
   - `data/raw/FinSen_US_Categorized.csv`

3. **Run data preparation:**
   ```bash
   python src/prep_finsen.py --raw-dir data/raw --output data/processed/finsen_clean.csv
   ```

4. **Run sentiment scoring, market alignment, correlations, and baselines:**
   ```bash
   # Default: uses ProsusAI/finbert (auto-fallback to lexicon if offline) and yfinance ^GSPC
   python src/sentiment_and_market.py

   # Offline / quick smoke run:
   python src/sentiment_and_market.py --backend lexicon --sp500-csv data/raw/sp500.csv
   ```

5. **Launch the live Jupyter summary notebook:**
   ```bash
   jupyter notebook notebooks/finsen_summary.ipynb
   ```

6. **Deploy SQL Server schema and views:**
   Execute `sql/01_finsen_schema_and_views.sql` in SQL Server Management Studio (SSMS) or `sqlcmd`, bulk-load `finsen_clean.csv` into `dbo.staging_finsen_news` and `daily_sentiment_sp500.csv` into `dbo.fact_daily_sentiment_market`, then query `dbo.vw_category_sentiment_returns` and `dbo.vw_regime_sentiment`.
