"""Sentiment scoring, S&P 500 alignment, correlation analysis, and baseline modeling.

Reads ``data/processed/finsen_clean.csv``, scores article sentiment with
``ProsusAI/finbert`` (falling back cleanly to a deterministic financial lexicon
if ``transformers``/``torch`` are unavailable or offline), maps non-trading-day
news forward to the next ``^GSPC`` trading day, aggregates daily sentiment,
fetches daily S&P 500 data via ``yfinance`` (with local CSV fallback), computes
``t`` and ``t+1`` returns and correlations, and evaluates a strictly
chronological (pre-2020 train vs. 2020+ test) Logistic Regression and
GradientBoostingClassifier baseline for ``t+1`` return direction.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_INPUT_PATH: Final[Path] = Path("data/processed/finsen_clean.csv")
DEFAULT_OUTPUT_PATH: Final[Path] = Path("data/processed/daily_sentiment_sp500.csv")
DEFAULT_SP500_CSV: Final[Path] = Path("data/raw/sp500.csv")
FINBERT_MODEL_NAME: Final[str] = "ProsusAI/finbert"
SPLIT_DATE: Final[str] = "2020-01-01"

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-zA-Z]+")

# Concise Loughran-McDonald-inspired financial lexicon for offline fallback only.
_POSITIVE_WORDS: Final[frozenset[str]] = frozenset(
    {
        "beat", "beats", "beating", "boom", "bullish", "climb", "climbed", "climbs",
        "dovish", "ease", "eased", "easing", "expand", "expanded", "expanding",
        "expansion", "gain", "gained", "gains", "grow", "growing", "growth",
        "high", "higher", "highs", "improve", "improved", "improvement", "improving",
        "increase", "increased", "increases", "jump", "jumped", "optimism",
        "optimistic", "outperform", "positive", "profit", "profits", "rally",
        "rallied", "rebound", "rebounded", "recover", "recovered", "recovery",
        "record", "resilient", "rise", "risen", "rises", "rising", "robust",
        "soar", "soared", "stable", "stimulus", "strength", "strengthen",
        "strong", "stronger", "surge", "surged", "surplus", "upbeat", "upgrade",
        "upgraded", "upside",
    }
)
_NEGATIVE_WORDS: Final[frozenset[str]] = frozenset(
    {
        "bearish", "collapse", "contraction", "crash", "crisis", "cut", "cuts",
        "decline", "declined", "declines", "default", "deficit", "dip", "downgrade",
        "downgraded", "downside", "drop", "dropped", "drops", "fall", "falling",
        "falls", "fear", "fears", "fell", "hawkish", "inflation", "layoff",
        "layoffs", "loss", "losses", "low", "lower", "lows", "miss", "missed",
        "plunge", "plunged", "pressure", "recession", "risk", "risks", "selloff",
        "sharp", "shrink", "slump", "slumped", "slow", "slowdown", "slowed",
        "slowing", "stagnation", "stress", "tariff", "tariffs", "tighten",
        "tightening", "tumble", "tumbled", "uncertainty", "unemployment", "volatility",
        "weak", "weaken", "weakened", "weaker", "weakness", "worse", "worsen",
    }
)
_NEGATORS: Final[frozenset[str]] = frozenset(
    {"not", "no", "never", "below", "without", "fails", "failed"}
)

MODEL_FEATURES: Final[list[str]] = [
    "mean_sentiment",
    "article_count",
    "positive_share",
    "negative_share",
    "sentiment_ma_5d",
    "sentiment_ma_20d",
    "sentiment_lag_1d",
    "sentiment_delta_1d",
    "article_count_ma_5d",
    "ret_t",
    "ret_t_lag_1d",
    "vol_5d",
]

LOGGER = logging.getLogger(__name__)


def classify_macro_regime(dates: pd.Series) -> pd.Series:
    """Assign each trading date to a macro regime matching SQL analytical views."""
    dt = pd.to_datetime(dates)
    regime = np.full(len(dt), "Other / Normal Expansion", dtype=object)
    regime[(dt >= "2007-12-01") & (dt <= "2009-06-30")] = "2008 Financial Crisis"
    regime[(dt >= "2020-02-01") & (dt <= "2020-12-31")] = "2020 COVID Shock"
    regime[(dt >= "2022-01-01") & (dt <= "2022-12-31")] = "2022 Rate/Inflation Cycle"
    return pd.Series(regime, index=dates.index, name="macro_regime")


def _score_with_finbert(
    texts: list[str],
    batch_size: int = 32,
    max_length: int = 256,
) -> pd.DataFrame:
    """Score texts using ``ProsusAI/finbert`` via Hugging Face Transformers."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Loading %s on device=%s ...", FINBERT_MODEL_NAME, device)

    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
    model.to(device)
    model.eval()

    # Map model output indices dynamically rather than hardcoding class order.
    id2label = {idx: label.lower() for idx, label in model.config.id2label.items()}
    pos_idx = next(i for i, lbl in id2label.items() if "pos" in lbl)
    neg_idx = next(i for i, lbl in id2label.items() if "neg" in lbl)
    neu_idx = next(i for i, lbl in id2label.items() if "neu" in lbl)

    probs_pos: list[float] = []
    probs_neg: list[float] = []
    probs_neu: list[float] = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_pos.extend(probs[:, pos_idx].tolist())
            probs_neg.extend(probs[:, neg_idx].tolist())
            probs_neu.extend(probs[:, neu_idx].tolist())

    p_pos = np.asarray(probs_pos, dtype=float)
    p_neg = np.asarray(probs_neg, dtype=float)
    p_neu = np.asarray(probs_neu, dtype=float)
    scores = p_pos - p_neg

    labels = np.where(
        (p_pos >= p_neg) & (p_pos >= p_neu),
        "positive",
        np.where((p_neg >= p_pos) & (p_neg >= p_neu), "negative", "neutral"),
    )

    return pd.DataFrame(
        {
            "p_positive": p_pos,
            "p_negative": p_neg,
            "p_neutral": p_neu,
            "sentiment_score": scores,
            "sentiment_label": labels,
            "sentiment_backend": "finbert",
        }
    )


def _score_with_lexicon(texts: list[str]) -> pd.DataFrame:
    """Deterministic offline financial-lexicon fallback scorer.

    Handles a 2-token negation window and returns normalized polarity in [-1, 1].
    """
    p_pos_list: list[float] = []
    p_neg_list: list[float] = []
    p_neu_list: list[float] = []
    scores: list[float] = []
    labels: list[str] = []

    for text in texts:
        tokens = _TOKEN_RE.findall(text.lower())
        pos_hits = 0
        neg_hits = 0
        for i, tok in enumerate(tokens):
            window = tokens[max(0, i - 2) : i]
            negated = any(w in _NEGATORS for w in window)
            if tok in _POSITIVE_WORDS:
                if negated:
                    neg_hits += 1
                else:
                    pos_hits += 1
            elif tok in _NEGATIVE_WORDS:
                if negated:
                    pos_hits += 1
                else:
                    neg_hits += 1

        total = pos_hits + neg_hits
        if total == 0:
            p_pos, p_neg, p_neu, score, label = 0.0, 0.0, 1.0, 0.0, "neutral"
        else:
            score = (pos_hits - neg_hits) / total
            # Map hit share onto pseudo-probabilities summing to 1.
            signal_strength = min(0.85, 0.35 + 0.1 * total)
            p_pos = signal_strength * (pos_hits / total)
            p_neg = signal_strength * (neg_hits / total)
            p_neu = max(0.0, 1.0 - p_pos - p_neg)
            label = "positive" if score > 0.1 else ("negative" if score < -0.1 else "neutral")

        p_pos_list.append(p_pos)
        p_neg_list.append(p_neg)
        p_neu_list.append(p_neu)
        scores.append(score)
        labels.append(label)

    return pd.DataFrame(
        {
            "p_positive": p_pos_list,
            "p_negative": p_neg_list,
            "p_neutral": p_neu_list,
            "sentiment_score": scores,
            "sentiment_label": labels,
            "sentiment_backend": "lexicon_fallback",
        }
    )


def score_articles(
    df: pd.DataFrame,
    backend: str = "auto",
    batch_size: int = 32,
) -> pd.DataFrame:
    """Score article sentiment using FinBERT with optional offline lexicon fallback.

    Args:
        df: Cleaned FinSen dataframe containing ``title`` and ``content_clean``.
        backend: ``"auto"`` (try FinBERT, fall back offline), ``"finbert"``
            (require FinBERT), or ``"lexicon"`` (force offline lexicon).
        batch_size: Inference batch size for FinBERT.

    Returns:
        Copy of ``df`` with sentiment probability, score, label, and backend columns.
    """
    texts = (
        df["title"].fillna("").astype(str).str.strip()
        + ". "
        + df["content_clean"].fillna("").astype(str).str.strip()
    ).tolist()

    if backend == "lexicon":
        LOGGER.info("Using offline lexicon fallback (--backend=lexicon).")
        scored = _score_with_lexicon(texts)
    elif backend == "finbert":
        scored = _score_with_finbert(texts, batch_size=batch_size)
    else:
        try:
            scored = _score_with_finbert(texts, batch_size=batch_size)
        except Exception as exc:
            LOGGER.warning(
                "FinBERT unavailable (%s: %s). Falling back to offline financial lexicon.",
                type(exc).__name__,
                exc,
            )
            scored = _score_with_lexicon(texts)

    result = df.reset_index(drop=True).copy()
    for col in scored.columns:
        result[col] = scored[col].values
    return result


def _standardize_sp500_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance or local CSV S&P 500 OHLCV columns."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(col[0]) for col in df.columns]

    rename_map = {
        "Date": "trading_date",
        "date": "trading_date",
        "Open": "sp500_open",
        "open": "sp500_open",
        "High": "sp500_high",
        "high": "sp500_high",
        "Low": "sp500_low",
        "low": "sp500_low",
        "Close": "sp500_close",
        "close": "sp500_close",
        "Adj Close": "sp500_adj_close",
        "adj_close": "sp500_adj_close",
        "Volume": "sp500_volume",
        "volume": "sp500_volume",
    }
    df = df.rename(columns=rename_map)

    if "trading_date" not in df.columns:
        df = df.reset_index().rename(columns={"index": "trading_date", "Date": "trading_date"})

    if "sp500_close" not in df.columns and "sp500_adj_close" in df.columns:
        df["sp500_close"] = df["sp500_adj_close"]

    required = {"trading_date", "sp500_close"}
    if missing := required - set(df.columns):
        raise ValueError(f"S&P 500 data missing required columns: {sorted(missing)}")

    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.tz_localize(None).dt.normalize()
    for col in ["sp500_open", "sp500_high", "sp500_low", "sp500_close", "sp500_volume"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df[["trading_date", "sp500_open", "sp500_high", "sp500_low", "sp500_close", "sp500_volume"]]
        .dropna(subset=["trading_date", "sp500_close"])
        .drop_duplicates(subset=["trading_date"], keep="last")
        .sort_values("trading_date")
        .reset_index(drop=True)
    )
    return df


def fetch_sp500_data(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    local_csv: Path = DEFAULT_SP500_CSV,
) -> pd.DataFrame:
    """Fetch daily ``^GSPC`` OHLCV via ``yfinance`` with local CSV fallback.

    Args:
        start_date: Inclusive lower bound (buffered earlier upstream for ``ret_t``).
        end_date: Inclusive upper bound (buffered later upstream for ``ret_t_plus_1``).
        local_csv: Fallback local CSV path if ``yfinance`` fails or is offline.

    Returns:
        Sorted dataframe of daily ``^GSPC`` prices.
    """
    fetch_start = (start_date - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    fetch_end = (end_date + pd.Timedelta(days=10)).strftime("%Y-%m-%d")

    try:
        import yfinance as yf

        LOGGER.info("Downloading ^GSPC via yfinance (%s to %s) ...", fetch_start, fetch_end)
        raw = yf.download(
            "^GSPC",
            start=fetch_start,
            end=fetch_end,
            auto_adjust=False,
            progress=False,
        )
        if raw is not None and not raw.empty:
            sp500 = _standardize_sp500_frame(raw)
            LOGGER.info("Fetched %d ^GSPC trading days from yfinance.", len(sp500))
            return sp500
        LOGGER.warning("yfinance returned empty data; checking local CSV fallback.")
    except Exception as exc:
        LOGGER.warning(
            "yfinance download failed (%s: %s). Checking local CSV fallback: %s",
            type(exc).__name__,
            exc,
            local_csv,
        )

    if local_csv.exists():
        LOGGER.info("Loading ^GSPC fallback CSV from %s", local_csv)
        return _standardize_sp500_frame(pd.read_csv(local_csv))

    raise RuntimeError(
        "Unable to load S&P 500 (^GSPC) data via yfinance or local fallback CSV. "
        f"Provide a CSV with Date and Close columns at {local_csv} or pass --sp500-csv."
    )


def map_to_next_trading_day(
    article_dates: pd.Series,
    trading_calendar: pd.Series,
) -> pd.Series:
    """Map each article date to itself if a trading day, else the next trading day.

    Uses ``numpy.searchsorted(..., side='left')`` so weekend and holiday news is
    attributed to the first actionable session without look-ahead into prior days.
    """
    calendar_ns = np.sort(pd.to_datetime(trading_calendar).to_numpy(dtype="datetime64[ns]"))
    article_ns = pd.to_datetime(article_dates).to_numpy(dtype="datetime64[ns]")
    indices = np.searchsorted(calendar_ns, article_ns, side="left")

    mapped = np.full(len(article_ns), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid_mask = indices < len(calendar_ns)
    mapped[valid_mask] = calendar_ns[indices[valid_mask]]
    return pd.Series(mapped, index=article_dates.index, name="trading_date")


def build_daily_panel(
    scored_articles: pd.DataFrame,
    sp500: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate scored articles to trading-day grain and merge with S&P 500 returns.

    All rolling/lag features are strictly causal (computed on rows ``<= t``).
    Only ``ret_t_plus_1`` and ``direction_t_plus_1`` are shifted backward (``-1``)
    solely to serve as prediction targets.
    """
    articles = scored_articles.copy()
    articles["article_date_dt"] = pd.to_datetime(articles["article_date"]).dt.normalize()
    articles["trading_date"] = map_to_next_trading_day(
        articles["article_date_dt"], sp500["trading_date"]
    )
    unmapped = int(articles["trading_date"].isna().sum())
    if unmapped > 0:
        LOGGER.warning("Dropped %d articles past end of S&P 500 calendar.", unmapped)
    articles = articles.dropna(subset=["trading_date"])

    articles["is_positive"] = (articles["sentiment_label"] == "positive").astype(float)
    articles["is_neutral"] = (articles["sentiment_label"] == "neutral").astype(float)
    articles["is_negative"] = (articles["sentiment_label"] == "negative").astype(float)

    daily_sent = (
        articles.groupby("trading_date", as_index=False)
        .agg(
            article_count=("article_id", "count"),
            mean_sentiment=("sentiment_score", "mean"),
            sentiment_std=("sentiment_score", "std"),
            positive_share=("is_positive", "mean"),
            neutral_share=("is_neutral", "mean"),
            negative_share=("is_negative", "mean"),
            sentiment_backend=("sentiment_backend", "first"),
        )
    )

    # Filter market calendar to the FinSen article span (keeping boundary days for returns).
    mkt = sp500.copy()
    mkt["ret_t"] = mkt["sp500_close"].pct_change()
    mkt["ret_t_plus_1"] = mkt["ret_t"].shift(-1)
    mkt["direction_t_plus_1"] = (mkt["ret_t_plus_1"] > 0).astype("Int64")
    mkt.loc[mkt["ret_t_plus_1"].isna(), "direction_t_plus_1"] = pd.NA

    min_td = daily_sent["trading_date"].min()
    max_td = daily_sent["trading_date"].max()
    mkt = mkt.loc[(mkt["trading_date"] >= min_td) & (mkt["trading_date"] <= max_td)].copy()

    panel = mkt.merge(daily_sent, on="trading_date", how="left")
    panel["article_count"] = panel["article_count"].fillna(0).astype(int)
    panel["sentiment_backend"] = panel["sentiment_backend"].ffill().bfill()

    # Causal rolling & lagged features (strictly information available at close of day t).
    filled_sent = panel["mean_sentiment"].ffill().fillna(0.0)
    panel["sentiment_ma_5d"] = filled_sent.rolling(window=5, min_periods=1).mean()
    panel["sentiment_ma_20d"] = filled_sent.rolling(window=20, min_periods=1).mean()
    panel["sentiment_lag_1d"] = filled_sent.shift(1)
    panel["sentiment_delta_1d"] = filled_sent - panel["sentiment_lag_1d"]
    panel["article_count_ma_5d"] = panel["article_count"].rolling(window=5, min_periods=1).mean()
    panel["ret_t_lag_1d"] = panel["ret_t"].shift(1)
    panel["vol_5d"] = panel["ret_t"].rolling(window=5, min_periods=2).std()

    panel["year"] = panel["trading_date"].dt.year.astype(int)
    panel["month"] = panel["trading_date"].dt.month.astype(int)
    panel["macro_regime"] = classify_macro_regime(panel["trading_date"])

    ordered_cols = [
        "trading_date",
        "year",
        "month",
        "macro_regime",
        "article_count",
        "mean_sentiment",
        "sentiment_std",
        "positive_share",
        "neutral_share",
        "negative_share",
        "sentiment_ma_5d",
        "sentiment_ma_20d",
        "sentiment_lag_1d",
        "sentiment_delta_1d",
        "article_count_ma_5d",
        "sp500_open",
        "sp500_high",
        "sp500_low",
        "sp500_close",
        "sp500_volume",
        "ret_t",
        "ret_t_lag_1d",
        "vol_5d",
        "ret_t_plus_1",
        "direction_t_plus_1",
        "sentiment_backend",
    ]
    return panel[ordered_cols].sort_values("trading_date").reset_index(drop=True)


def compute_correlations(panel: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute Pearson and Spearman correlations between sentiment and S&P 500 returns."""
    active = panel.loc[panel["article_count"] > 0].copy()
    metrics = ["mean_sentiment", "positive_share", "negative_share", "sentiment_ma_5d"]
    results: dict[str, dict[str, float]] = {}

    for col in metrics:
        pair_t = active[[col, "ret_t"]].dropna()
        pair_t1 = active[[col, "ret_t_plus_1"]].dropna()
        results[col] = {
            "pearson_ret_t": float(pair_t[col].corr(pair_t["ret_t"], method="pearson")),
            "spearman_ret_t": float(pair_t[col].corr(pair_t["ret_t"], method="spearman")),
            "pearson_ret_t1": float(pair_t1[col].corr(pair_t1["ret_t_plus_1"], method="pearson")),
            "spearman_ret_t1": float(pair_t1[col].corr(pair_t1["ret_t_plus_1"], method="spearman")),
        }
    return results


def evaluate_baseline_models(
    panel: pd.DataFrame,
    split_date: str = SPLIT_DATE,
) -> dict[str, dict[str, float]]:
    """Run chronological pre-2020 vs. 2020+ classification baselines for ``t+1`` direction.

    Models use only news-active trading days with complete causal features up to day ``t``.
    Standard scaling is fit strictly on the training split inside a scikit-learn Pipeline.
    """
    model_df = (
        panel.loc[panel["article_count"] > 0, ["trading_date", "direction_t_plus_1"] + MODEL_FEATURES]
        .dropna()
        .sort_values("trading_date")
        .reset_index(drop=True)
    )

    split_ts = pd.Timestamp(split_date)
    train = model_df.loc[model_df["trading_date"] < split_ts]
    test = model_df.loc[model_df["trading_date"] >= split_ts]

    if len(train) < 30 or len(test) < 10:
        raise ValueError(
            f"Insufficient rows for chronological split at {split_date}: "
            f"train={len(train)}, test={len(test)}"
        )

    X_train, y_train = train[MODEL_FEATURES], train["direction_t_plus_1"].astype(int)
    X_test, y_test = test[MODEL_FEATURES], test["direction_t_plus_1"].astype(int)

    majority_class = int(y_train.mode().iloc[0])
    majority_acc = float((y_test == majority_class).mean())

    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42,
        ),
    }

    metrics: dict[str, dict[str, float]] = {
        "meta": {
            "train_rows": float(len(train)),
            "test_rows": float(len(test)),
            "train_up_rate": float(y_train.mean()),
            "test_up_rate": float(y_test.mean()),
            "majority_baseline_accuracy": majority_acc,
        }
    }

    for name, estimator in models.items():
        estimator.fit(X_train, y_train)
        preds = estimator.predict(X_test)
        probas = estimator.predict_proba(X_test)[:, 1]

        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probas)) if y_test.nunique() > 1 else float("nan"),
        }

    return metrics


def print_summary(
    panel: pd.DataFrame,
    correlations: dict[str, dict[str, float]],
    model_metrics: dict[str, dict[str, float]],
) -> None:
    """Print key dataset, correlation, and out-of-sample model metrics."""
    backend = panel["sentiment_backend"].dropna().iloc[0] if not panel.empty else "unknown"
    active_days = int((panel["article_count"] > 0).sum())
    print("\n=== FinSen Sentiment & S&P 500 Pipeline Summary ===")
    print(f"Sentiment backend : {backend}")
    print(
        f"Trading days      : {len(panel)} ({active_days} news-active) | "
        f"{panel['trading_date'].min().date()} to {panel['trading_date'].max().date()}"
    )
    print(f"Total articles    : {int(panel['article_count'].sum())}")

    print("\n--- Correlations (News-Active Trading Days) ---")
    print(f"{'Metric':<18} {'Pear(t)':>9} {'Spear(t)':>9} {'Pear(t+1)':>10} {'Spear(t+1)':>11}")
    for metric, vals in correlations.items():
        print(
            f"{metric:<18} {vals['pearson_ret_t']:>9.4f} {vals['spearman_ret_t']:>9.4f} "
            f"{vals['pearson_ret_t1']:>10.4f} {vals['spearman_ret_t1']:>11.4f}"
        )

    meta = model_metrics["meta"]
    print(f"\n--- Baseline Direction Models (Train < {SPLIT_DATE} | Test >= {SPLIT_DATE}) ---")
    print(
        f"Train rows: {int(meta['train_rows'])} (up={meta['train_up_rate']:.3f}) | "
        f"Test rows: {int(meta['test_rows'])} (up={meta['test_up_rate']:.3f}) | "
        f"Majority baseline acc: {meta['majority_baseline_accuracy']:.4f}"
    )
    print(f"{'Model':<22} {'Acc':>7} {'BalAcc':>8} {'Prec':>7} {'Rec':>7} {'F1':>7} {'ROC-AUC':>8}")
    for name in ("logistic_regression", "gradient_boosting"):
        m = model_metrics[name]
        print(
            f"{name:<22} {m['accuracy']:>7.4f} {m['balanced_accuracy']:>8.4f} "
            f"{m['precision']:>7.4f} {m['recall']:>7.4f} {m['f1']:>7.4f} {m['roc_auc']:>8.4f}"
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Score FinSen sentiment, align with ^GSPC, and train baseline models."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Input cleaned CSV (default: data/processed/finsen_clean.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output daily panel CSV (default: data/processed/daily_sentiment_sp500.csv).",
    )
    parser.add_argument(
        "--sp500-csv",
        type=Path,
        default=DEFAULT_SP500_CSV,
        help="Local S&P 500 CSV fallback (default: data/raw/sp500.csv).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "finbert", "lexicon"),
        default="auto",
        help="Sentiment scoring backend (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for FinBERT inference (default: 32).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Cleaned FinSen dataset not found at {args.input}. Run src/prep_finsen.py first."
        )

    clean_df = pd.read_csv(args.input)
    scored_df = score_articles(clean_df, backend=args.backend, batch_size=args.batch_size)

    article_dates = pd.to_datetime(scored_df["article_date"])
    sp500_df = fetch_sp500_data(
        start_date=article_dates.min(),
        end_date=article_dates.max(),
        local_csv=args.sp500_csv,
    )

    panel = build_daily_panel(scored_df, sp500_df)
    correlations = compute_correlations(panel)
    model_metrics = evaluate_baseline_models(panel, split_date=SPLIT_DATE)

    output_df = panel.copy()
    output_df["trading_date"] = output_df["trading_date"].dt.strftime("%Y-%m-%d")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output, index=False, encoding="utf-8")
    LOGGER.info("Saved daily sentiment + S&P 500 panel to %s (%d rows).", args.output, len(output_df))

    print_summary(panel, correlations, model_metrics)


if __name__ == "__main__":
    main()
