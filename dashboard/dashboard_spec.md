# FinSen Sentiment & S&P 500 — 2-Page BI Dashboard Specification

**Tools:** Tableau Desktop / Cloud or Microsoft Power BI  
**Primary Sources:** `dbo.fact_daily_sentiment_market` (`data/processed/daily_sentiment_sp500.csv`), `dbo.vw_category_sentiment_returns`, `dbo.vw_regime_sentiment`  
**Coverage:** 15,534 articles across 12 categories and 144 tags | `2007-06-04` to `2023-07-16`  
**Color Palette:** Colorblind-safe diverging sentiment scale — Negative `#B2182B`, Neutral `#F0F0F0`, Positive `#2166AC`; S&P 500 Price `#1F2937`; Macro Regime bands `#E5E7EB` (25% opacity).

---

## Page 1: S&P 500 vs. Rolling Sentiment Overview

**Goal:** Show how US financial news polarity co-moves with the S&P 500 across calm expansions and major macro shocks.

### Global Filter Bar (Top Strip)
| Filter | Field | Control Type | Behavior |
|---|---|---|---|
| **Category** | `category` (12 values) | Multi-select dropdown | Filters all visuals; cascades to `Tag` |
| **Tag** | `tag` (144 values) | Searchable dropdown (*Only Relevant Values*) | Drill into specific indicators (e.g., *Interest Rate*, *Inflation Rate*, *Earnings*) |
| **Year** | `year` (2007–2023) | Range slider / dropdown | Zooms KPI cards, trend line, and volume strip |
| **Rolling Window** *(param)* | `5d` / `20d` / `60d` | Single-select toggle | Switches rolling sentiment smoothing line |

### KPI Cards (Row 1 — 5 Equal Cards)
1. **Mean Daily Sentiment** — Average polarity (`-1.00` to `+1.00`), formatted with delta vs. full-corpus average.
2. **S&P 500 Period Return** — `(Last Close / First Close) - 1` for selected date window.
3. **Next-Day Up Rate (`t+1`)** — `%` of news-active days where `ret_t_plus_1 > 0` (annotated vs. unconditional baseline).
4. **Total Articles** — `COUNT(article_id)` with avg articles per active trading day.
5. **Sentiment ↔ `ret_t+1` Corr** — Pearson `r` across filtered active days (shows signal strength honestly).

### Main Visuals
- **Primary Chart (Full Width, ~55% height):** Dual-axis combo line chart
  - **X-Axis:** `trading_date` (continuous)
  - **Left Y-Axis:** `sp500_close` (solid dark slate line, linear or optional log-scale toggle)
  - **Right Y-Axis:** Rolling `mean_sentiment` (`sentiment_ma_20d` default, diverging color-encoded line)
  - **Reference Bands:** Vertical shaded annotations for **2008 Financial Crisis** (`2007-12`–`2009-06`), **2020 COVID Shock** (`2020-02`–`2020-12`), and **2022 Rate/Inflation Cycle** (`2022-01`–`2022-12`).
- **Secondary Strip (Full Width, ~20% height):** Synchronized daily `article_count` bar chart (highlights media spikes around shocks).
- **Bottom Split (~25% height):**
  - *Left:* **Regime Comparison Table** from `vw_regime_sentiment` (Regime, Trading Days, Articles, Avg Sentiment, Ann. Return, Ann. Vol, `corr_sentiment_ret_t1`).
  - *Right:* **Sentiment Mix** 100% stacked bar by Year (`positive_share`, `neutral_share`, `negative_share`).

### Core Measures (Tableau / Power BI)
```dax
-- Power BI DAX
Avg Sentiment = AVERAGE(fact_daily_sentiment_market[mean_sentiment])
Next-Day Up Rate = AVERAGE(fact_daily_sentiment_market[direction_t_plus_1])
Period Return =
    DIVIDE(
        LOOKUPVALUE(fact_daily_sentiment_market[sp500_close], fact_daily_sentiment_market[trading_date], MAX(fact_daily_sentiment_market[trading_date])),
        LOOKUPVALUE(fact_daily_sentiment_market[sp500_close], fact_daily_sentiment_market[trading_date], MIN(fact_daily_sentiment_market[trading_date]))
    ) - 1
```

---

## Page 2: Category Return Lift & Monthly Sentiment Heatmap

**Goal:** Identify which news themes exhibit the largest next-day return lift relative to the S&P 500 baseline and expose seasonal/multi-year sentiment clusters.

### Filter Bar
- `Category` (12 values), `Tag` (144 values, cascading), `Year` (2007–2023), plus **Min Article Count** parameter (default `n >= 20`) to suppress small-sample noise on Tag drill-downs.

### Main Visuals
- **Left Panel (~45% width): Category Return Lift Chart** (`vw_category_sentiment_returns`)
  - **Type:** Horizontal diverging bar chart sorted descending by `ret_t1_lift_bps`.
  - **Metric:** `(AVG(ret_t_plus_1) - Baseline_AVG(ret_t_plus_1)) * 10,000` (basis points).
  - **Color:** Mean category sentiment (diverging blue/gray/red).
  - **Reference Line:** `0 bps` (unconditional S&P 500 daily baseline).
  - **Interactivity:** Clicking a Category cross-filters the Heatmap and reveals Tag-level breakdown (`144` tags) in the tooltip and bottom scatter plot.
- **Right Panel (~55% width): Monthly Sentiment Heatmap**
  - **Type:** Matrix / highlight table.
  - **Rows:** `year` (`2007` at top to `2023` at bottom).
  - **Columns:** `month` (`Jan`–`Dec`).
  - **Color Fill:** Monthly mean `sentiment_score` (diverging `#B2182B` ↔ `#F0F0F0` ↔ `#2166AC`, symmetric range centered at `0.0`).
  - **Tooltip:** Mean Sentiment, Article Count, Positive/Negative Share, Monthly S&P 500 Return, Next-Day Hit Rate.
- **Bottom Strip (Full Width): Tag Signal vs. Lift Scatter Plot**
  - **X-Axis:** `mean_sentiment` | **Y-Axis:** `ret_t1_lift_bps` | **Size:** `article_count` | **Color:** `category` (filtered by `Min Article Count`).

---

## QA & Design Checklist
- Confirm `non-trading-day` news maps forward to `trading_date` (no weekend orphans).
- Keep diverging sentiment color scale **symmetric around `0.0`** so mild neutral values are never visually exaggerated.
- Show `article_count` in every tooltip and warn users when filtered `n < 20`.
- Verify keyboard tab order, descriptive chart titles (insight-first subtitles), and colorblind readability.
