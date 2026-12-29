/* ============================================================================
   FinSen Financial Sentiment & S&P 500 Market Movement — T-SQL Schema & Views
   Target Dialect : Microsoft SQL Server (T-SQL)
   Data Coverage  : 15,534 articles (2007-06-04 to 2023-07-16),
                    12 categories, 144 tags, daily ^GSPC trading calendar
   Objects Created:
     1. dbo.staging_finsen_news          (Article-level cleaned & scored news)
     2. dbo.fact_daily_sentiment_market  (Trading-day sentiment + S&P 500 fact)
     3. dbo.vw_category_sentiment_returns(Category/Tag sentiment & return lift)
     4. dbo.vw_regime_sentiment          (2008 / 2020 / 2022 macro regimes)
   ============================================================================ */

SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

/* ----------------------------------------------------------------------------
   1. Staging Table: Cleaned Article-Level FinSen News
      Load directly from data/processed/finsen_clean.csv.
      trading_date, sentiment_score, sentiment_label, and sentiment_backend
      can be populated after running src/sentiment_and_market.py.
   ---------------------------------------------------------------------------- */
IF OBJECT_ID(N'dbo.staging_finsen_news', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.staging_finsen_news
    (
        article_id         INT            NOT NULL,
        title              NVARCHAR(500)  NOT NULL,
        tag                NVARCHAR(120)  NOT NULL,
        category           NVARCHAR(120)  NOT NULL,
        time_raw           VARCHAR(20)    NULL,
        article_date       DATE           NOT NULL,
        [year]             SMALLINT       NOT NULL,
        [month]            TINYINT        NOT NULL,
        day_of_week        VARCHAR(12)    NOT NULL,
        content_clean      NVARCHAR(MAX)  NOT NULL,
        char_count         INT            NOT NULL,
        word_count         INT            NOT NULL,
        -- Post-scoring fields (optional on initial ingest of finsen_clean.csv)
        trading_date       DATE           NULL,
        sentiment_score    DECIMAL(9, 6)  NULL,  -- p_positive - p_negative in [-1, 1]
        sentiment_label    VARCHAR(16)    NULL,  -- positive | neutral | negative
        sentiment_backend  VARCHAR(32)    NULL,  -- finbert | lexicon_fallback
        ingested_at_utc    DATETIME2(0)   NOT NULL CONSTRAINT DF_staging_finsen_ingested DEFAULT (SYSUTCDATETIME()),

        CONSTRAINT PK_staging_finsen_news PRIMARY KEY CLUSTERED (article_id),
        CONSTRAINT CK_staging_finsen_month CHECK ([month] BETWEEN 1 AND 12),
        CONSTRAINT CK_staging_finsen_sentiment_score CHECK (sentiment_score IS NULL OR sentiment_score BETWEEN -1.0 AND 1.0),
        CONSTRAINT CK_staging_finsen_sentiment_label CHECK (sentiment_label IS NULL OR sentiment_label IN ('positive', 'neutral', 'negative'))
    );
END;
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_staging_finsen_article_date' AND object_id = OBJECT_ID(N'dbo.staging_finsen_news')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_staging_finsen_article_date
        ON dbo.staging_finsen_news (article_date)
        INCLUDE (category, tag, trading_date, sentiment_score, sentiment_label);
END;
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_staging_finsen_cat_tag' AND object_id = OBJECT_ID(N'dbo.staging_finsen_news')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_staging_finsen_cat_tag
        ON dbo.staging_finsen_news (category, tag)
        INCLUDE (trading_date, sentiment_score, sentiment_label);
END;
GO

/* ----------------------------------------------------------------------------
   2. Fact Table: Daily Sentiment & S&P 500 Market Movement
      Grain: One row per S&P 500 trading day (^GSPC).
      Load directly from data/processed/daily_sentiment_sp500.csv.
      Non-trading-day news is mapped forward to the next trading_date upstream
      to prevent look-ahead leakage.
   ---------------------------------------------------------------------------- */
IF OBJECT_ID(N'dbo.fact_daily_sentiment_market', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.fact_daily_sentiment_market
    (
        trading_date         DATE            NOT NULL,
        [year]               SMALLINT        NOT NULL,
        [month]              TINYINT         NOT NULL,
        macro_regime         VARCHAR(40)     NOT NULL,
        -- Daily aggregated news sentiment (0 articles => NULL sentiment metrics)
        article_count        INT             NOT NULL CONSTRAINT DF_fact_article_count DEFAULT (0),
        mean_sentiment       DECIMAL(9, 6)   NULL,
        sentiment_std        DECIMAL(9, 6)   NULL,
        positive_share       DECIMAL(9, 6)   NULL,
        neutral_share        DECIMAL(9, 6)   NULL,
        negative_share       DECIMAL(9, 6)   NULL,
        sentiment_ma_5d      DECIMAL(9, 6)   NULL,
        sentiment_ma_20d     DECIMAL(9, 6)   NULL,
        sentiment_lag_1d     DECIMAL(9, 6)   NULL,
        -- S&P 500 (^GSPC) daily OHLCV and returns
        sp500_open           DECIMAL(12, 4)  NULL,
        sp500_high           DECIMAL(12, 4)  NULL,
        sp500_low            DECIMAL(12, 4)  NULL,
        sp500_close          DECIMAL(12, 4)  NOT NULL,
        sp500_volume         BIGINT          NULL,
        ret_t                DECIMAL(12, 8)  NULL,  -- close[t] / close[t-1] - 1
        ret_t_plus_1         DECIMAL(12, 8)  NULL,  -- close[t+1] / close[t] - 1
        direction_t_plus_1   BIT             NULL,  -- 1 if ret_t_plus_1 > 0 else 0
        sentiment_backend    VARCHAR(32)     NULL,
        loaded_at_utc        DATETIME2(0)    NOT NULL CONSTRAINT DF_fact_loaded_at DEFAULT (SYSUTCDATETIME()),

        CONSTRAINT PK_fact_daily_sentiment_market PRIMARY KEY CLUSTERED (trading_date),
        CONSTRAINT CK_fact_month CHECK ([month] BETWEEN 1 AND 12),
        CONSTRAINT CK_fact_article_count CHECK (article_count >= 0),
        CONSTRAINT CK_fact_shares CHECK (
            (positive_share IS NULL OR positive_share BETWEEN 0.0 AND 1.0)
            AND (neutral_share IS NULL OR neutral_share BETWEEN 0.0 AND 1.0)
            AND (negative_share IS NULL OR negative_share BETWEEN 0.0 AND 1.0)
        )
    );
END;
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_fact_daily_regime_year' AND object_id = OBJECT_ID(N'dbo.fact_daily_sentiment_market')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_fact_daily_regime_year
        ON dbo.fact_daily_sentiment_market (macro_regime, [year], [month])
        INCLUDE (article_count, mean_sentiment, ret_t, ret_t_plus_1, direction_t_plus_1);
END;
GO

/* ----------------------------------------------------------------------------
   3. Analytical View: Category & Tag Sentiment vs. S&P 500 Return Lift
      Summarizes all 12 categories and 144 tags, joining each article to its
      actionable trading_date (via COALESCE(n.trading_date, next_trading_date)
      fallback if trading_date has not yet been backfilled on staging).
   ---------------------------------------------------------------------------- */
CREATE OR ALTER VIEW dbo.vw_category_sentiment_returns
AS
WITH market_baseline AS
(
    SELECT
        AVG(CAST(ret_t AS FLOAT))              AS baseline_avg_ret_t,
        AVG(CAST(ret_t_plus_1 AS FLOAT))       AS baseline_avg_ret_t1,
        AVG(CAST(direction_t_plus_1 AS FLOAT)) AS baseline_up_rate_t1
    FROM dbo.fact_daily_sentiment_market
    WHERE ret_t_plus_1 IS NOT NULL
),
article_market AS
(
    SELECT
        n.article_id,
        n.category,
        n.tag,
        n.article_date,
        COALESCE(n.trading_date, next_td.trading_date) AS aligned_trading_date,
        CAST(COALESCE(n.sentiment_score, f.mean_sentiment) AS FLOAT) AS effective_sentiment,
        n.sentiment_label,
        CAST(f.ret_t AS FLOAT)              AS ret_t,
        CAST(f.ret_t_plus_1 AS FLOAT)       AS ret_t_plus_1,
        CAST(f.direction_t_plus_1 AS FLOAT) AS direction_t_plus_1
    FROM dbo.staging_finsen_news AS n
    OUTER APPLY
    (
        SELECT TOP (1) fm.trading_date
        FROM dbo.fact_daily_sentiment_market AS fm
        WHERE fm.trading_date >= n.article_date
        ORDER BY fm.trading_date ASC
    ) AS next_td
    INNER JOIN dbo.fact_daily_sentiment_market AS f
        ON f.trading_date = COALESCE(n.trading_date, next_td.trading_date)
),
corpus_totals AS
(
    SELECT COUNT(*) AS total_articles
    FROM dbo.staging_finsen_news
)
SELECT
    am.category,
    am.tag,
    COUNT(*)                                                                  AS article_count,
    CAST(COUNT(*) AS FLOAT) / NULLIF(MAX(ct.total_articles), 0)               AS corpus_share,
    COUNT(DISTINCT am.aligned_trading_date)                                   AS active_trading_days,
    MIN(am.article_date)                                                      AS first_article_date,
    MAX(am.article_date)                                                      AS last_article_date,
    -- Sentiment profile
    AVG(am.effective_sentiment)                                               AS mean_sentiment,
    STDEV(am.effective_sentiment)                                             AS std_sentiment,
    AVG(CASE WHEN am.sentiment_label = 'positive' THEN 1.0
             WHEN am.sentiment_label IS NOT NULL THEN 0.0 END)                AS positive_share,
    AVG(CASE WHEN am.sentiment_label = 'negative' THEN 1.0
             WHEN am.sentiment_label IS NOT NULL THEN 0.0 END)                AS negative_share,
    -- Market return alignment & lift vs. unconditional S&P 500 baseline (in bps)
    AVG(am.ret_t) * 10000.0                                                   AS avg_ret_t_bps,
    AVG(am.ret_t_plus_1) * 10000.0                                            AS avg_ret_t1_bps,
    (AVG(am.ret_t_plus_1) - MAX(mb.baseline_avg_ret_t1)) * 10000.0            AS ret_t1_lift_bps,
    AVG(am.direction_t_plus_1)                                                AS up_day_hit_rate_t1,
    AVG(am.direction_t_plus_1) - MAX(mb.baseline_up_rate_t1)                  AS hit_rate_lift_t1,
    -- Pearson correlation between sentiment and t+1 return within category/tag
    (
        COUNT(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN 1 END)
        * SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN am.effective_sentiment * am.ret_t_plus_1 END)
        - SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN am.effective_sentiment END)
          * SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN am.ret_t_plus_1 END)
    )
    / NULLIF(
        SQRT(
            CASE
                WHEN (
                    COUNT(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN SQUARE(am.effective_sentiment) END)
                    - SQUARE(SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN am.effective_sentiment END))
                )
                * (
                    COUNT(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN SQUARE(am.ret_t_plus_1) END)
                    - SQUARE(SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN am.ret_t_plus_1 END))
                ) > 0.0
                THEN (
                    COUNT(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN SQUARE(am.effective_sentiment) END)
                    - SQUARE(SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN am.effective_sentiment END))
                )
                * (
                    COUNT(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN SQUARE(am.ret_t_plus_1) END)
                    - SQUARE(SUM(CASE WHEN am.effective_sentiment IS NOT NULL AND am.ret_t_plus_1 IS NOT NULL THEN am.ret_t_plus_1 END))
                )
            END
        ),
        0.0
    )                                                                         AS corr_sentiment_ret_t1
FROM article_market AS am
CROSS JOIN market_baseline AS mb
CROSS JOIN corpus_totals AS ct
GROUP BY
    am.category,
    am.tag;
GO

/* ----------------------------------------------------------------------------
   4. Analytical View: Macro Regime Sentiment & Market Summary
      Compares the three major stress regimes against normal expansion periods:
        - 2008 Financial Crisis    : 2007-12-01 to 2009-06-30
        - 2020 COVID Shock         : 2020-02-01 to 2020-12-31
        - 2022 Rate/Inflation Cycle: 2022-01-01 to 2022-12-31
        - Other / Normal Expansion : All remaining trading days
   ---------------------------------------------------------------------------- */
CREATE OR ALTER VIEW dbo.vw_regime_sentiment
AS
WITH regime_tagged AS
(
    SELECT
        trading_date,
        CASE
            WHEN trading_date BETWEEN '2007-12-01' AND '2009-06-30' THEN '2008 Financial Crisis'
            WHEN trading_date BETWEEN '2020-02-01' AND '2020-12-31' THEN '2020 COVID Shock'
            WHEN trading_date BETWEEN '2022-01-01' AND '2022-12-31' THEN '2022 Rate/Inflation Cycle'
            ELSE 'Other / Normal Expansion'
        END                                  AS macro_regime,
        article_count,
        CAST(mean_sentiment AS FLOAT)        AS mean_sentiment,
        CAST(positive_share AS FLOAT)        AS positive_share,
        CAST(negative_share AS FLOAT)        AS negative_share,
        CAST(ret_t AS FLOAT)                 AS ret_t,
        CAST(ret_t_plus_1 AS FLOAT)          AS ret_t_plus_1,
        CAST(direction_t_plus_1 AS FLOAT)    AS direction_t_plus_1
    FROM dbo.fact_daily_sentiment_market
)
SELECT
    macro_regime,
    MIN(trading_date)                                                         AS regime_start_date,
    MAX(trading_date)                                                         AS regime_end_date,
    COUNT(*)                                                                  AS trading_days,
    SUM(CASE WHEN article_count > 0 THEN 1 ELSE 0 END)                        AS news_active_days,
    SUM(article_count)                                                        AS total_articles,
    AVG(CAST(article_count AS FLOAT))                                         AS avg_articles_per_day,
    -- Sentiment metrics
    AVG(mean_sentiment)                                                       AS avg_daily_sentiment,
    STDEV(mean_sentiment)                                                     AS std_daily_sentiment,
    AVG(positive_share)                                                       AS avg_positive_share,
    AVG(negative_share)                                                       AS avg_negative_share,
    -- S&P 500 performance & volatility
    AVG(ret_t) * 252.0                                                        AS annualized_return_approx,
    STDEV(ret_t) * SQRT(252.0)                                                AS annualized_volatility,
    AVG(ret_t) * 10000.0                                                      AS avg_ret_t_bps,
    AVG(ret_t_plus_1) * 10000.0                                               AS avg_ret_t1_bps,
    AVG(direction_t_plus_1)                                                   AS next_day_up_rate,
    -- Same-day & next-day Pearson correlations (daily mean sentiment vs. returns)
    (
        COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN 1 END)
        * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN mean_sentiment * ret_t END)
        - SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN mean_sentiment END)
          * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN ret_t END)
    )
    / NULLIF(
        SQRT(
            CASE
                WHEN (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN SQUARE(mean_sentiment) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN mean_sentiment END))
                )
                * (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN SQUARE(ret_t) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN ret_t END))
                ) > 0.0
                THEN (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN SQUARE(mean_sentiment) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN mean_sentiment END))
                )
                * (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN SQUARE(ret_t) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t IS NOT NULL THEN ret_t END))
                )
            END
        ),
        0.0
    )                                                                         AS corr_sentiment_ret_t,
    (
        COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN 1 END)
        * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN mean_sentiment * ret_t_plus_1 END)
        - SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN mean_sentiment END)
          * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN ret_t_plus_1 END)
    )
    / NULLIF(
        SQRT(
            CASE
                WHEN (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN SQUARE(mean_sentiment) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN mean_sentiment END))
                )
                * (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN SQUARE(ret_t_plus_1) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN ret_t_plus_1 END))
                ) > 0.0
                THEN (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN SQUARE(mean_sentiment) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN mean_sentiment END))
                )
                * (
                    COUNT(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN 1 END)
                    * SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN SQUARE(ret_t_plus_1) END)
                    - SQUARE(SUM(CASE WHEN mean_sentiment IS NOT NULL AND ret_t_plus_1 IS NOT NULL THEN ret_t_plus_1 END))
                )
            END
        ),
        0.0
    )                                                                         AS corr_sentiment_ret_t1
FROM regime_tagged
GROUP BY macro_regime;
GO
