"""Data preparation pipeline for the FinSen US Financial Sentiment dataset.

Loads ``FinSen_US_Categorized_Timestamp.csv`` and ``FinSen_US_Categorized.csv``,
audits duplicate rows, merges on ``['Title', 'Tag', 'Content']``, parses
``Time`` (``DD/MM/YYYY``) into calendar features, cleans scraper artifacts from
``Content``, and writes ``data/processed/finsen_clean.csv``.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Final

import pandas as pd

TIMESTAMP_FILENAME: Final[str] = "FinSen_US_Categorized_Timestamp.csv"
CATEGORY_FILENAME: Final[str] = "FinSen_US_Categorized.csv"
DEFAULT_RAW_DIR: Final[Path] = Path("data/raw")
DEFAULT_OUTPUT_PATH: Final[Path] = Path("data/processed/finsen_clean.csv")
MERGE_KEYS: Final[list[str]] = ["Title", "Tag", "Content"]

# Trailing scraper artifacts observed across the 2007-2023 FinSen corpus:
#   1. ISO-8601 timestamps appended to older rows, e.g. "2007-07-10T07:53:02.347"
#   2. Relative age strings glued to the end of newer rows, e.g. "3 days ago",
#      sometimes immediately following a 2-decimal stock price ("483.243 days ago").
_TRAILING_ISO_TS_RE: Final[re.Pattern[str]] = re.compile(
    r"\s*\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?\s*$"
)
_GLUED_DECIMAL_DAYS_AGO_RE: Final[re.Pattern[str]] = re.compile(
    r"(\.\d{2})\d{1,2}\s+days?\s+ago\s*$",
    flags=re.IGNORECASE,
)
_TRAILING_DAYS_AGO_RE: Final[re.Pattern[str]] = re.compile(
    r"\s*(?:\d+|a|an)\s+days?\s+ago\s*$",
    flags=re.IGNORECASE,
)
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")

# Common leading region labels placed between repeated Title and Tag text.
_KNOWN_REGIONS: Final[tuple[str, ...]] = (
    "United States",
    "United Kingdom",
    "Euro Area",
    "European Union",
    "Canada",
    "China",
    "Japan",
    "Germany",
    "France",
    "Global",
    "World",
)
_REGION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:" + "|".join(re.escape(r) for r in _KNOWN_REGIONS) + r")\b\s*",
    flags=re.IGNORECASE,
)

LOGGER = logging.getLogger(__name__)


def normalize_whitespace(text: str) -> str:
    """Replace non-breaking spaces and collapse repeated whitespace."""
    return _WHITESPACE_RE.sub(" ", text.replace("\xa0", " ")).strip()


def clean_content(content: str, title: str, tag: str) -> str:
    """Remove repeated title prefix, leading region/tag header, and trailing age strings.

    Args:
        content: Raw article content string from FinSen.
        title: Raw article title string.
        tag: Raw article tag string (e.g. ``"Stock Market"``, ``"stocks"``).

    Returns:
        Cleaned article body text with normalized whitespace.
    """
    if not isinstance(content, str):
        return ""

    text = normalize_whitespace(content)
    norm_title = normalize_whitespace(title) if isinstance(title, str) else ""
    norm_tag = normalize_whitespace(tag) if isinstance(tag, str) else ""

    # 1. Strip repeated Title prefix (case-insensitive).
    if norm_title and text.lower().startswith(norm_title.lower()):
        text = text[len(norm_title) :].lstrip(" -:|,\u2013\u2014")

    # 2. Strip leading region name (e.g. "United States") and immediately following Tag.
    region_match = _REGION_PREFIX_RE.match(text)
    if region_match:
        text = text[region_match.end() :]
        if norm_tag and text.lower().startswith(norm_tag.lower()):
            text = text[len(norm_tag) :].lstrip(" -:|,")
    elif norm_tag and text.lower().startswith(norm_tag.lower()):
        text = text[len(norm_tag) :].lstrip(" -:|,")

    # 3. Strip trailing ISO-8601 timestamps (older 2007-era rows).
    text = _TRAILING_ISO_TS_RE.sub("", text)

    # 4. Strip trailing "N days ago" strings while protecting 2-decimal trailing prices
    #    such as "483.243 days ago" -> "483.24".
    if _GLUED_DECIMAL_DAYS_AGO_RE.search(text):
        text = _GLUED_DECIMAL_DAYS_AGO_RE.sub(r"\1", text)
    else:
        text = _TRAILING_DAYS_AGO_RE.sub("", text)

    return normalize_whitespace(text)


def load_csv(path: Path) -> pd.DataFrame:
    """Load a FinSen CSV file with explicit string handling for text columns."""
    if not path.exists():
        raise FileNotFoundError(f"Expected input CSV not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def audit_and_deduplicate(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Log duplicate counts on full rows and merge keys, then drop exact key duplicates.

    Args:
        df: Raw dataframe loaded from CSV.
        name: Label used in logging output.

    Returns:
        Tuple of (deduplicated dataframe, duplicate audit counts).
    """
    full_dups = int(df.duplicated(keep="first").sum())
    key_dups = int(df.duplicated(subset=MERGE_KEYS, keep="first").sum())

    stats = {
        "rows_raw": int(len(df)),
        "exact_row_duplicates": full_dups,
        "merge_key_duplicates": key_dups,
    }
    LOGGER.info(
        "%s: rows=%d | exact_dups=%d | merge_key_dups=%d",
        name,
        stats["rows_raw"],
        full_dups,
        key_dups,
    )

    deduped = df.drop_duplicates(subset=MERGE_KEYS, keep="first").reset_index(drop=True)
    stats["rows_after_dedup"] = int(len(deduped))
    return deduped, stats


def parse_article_dates(time_series: pd.Series) -> pd.Series:
    """Parse FinSen ``Time`` values (``DD/MM/YYYY`` or ``D/MM/YYYY``) into timestamps."""
    parsed = pd.to_datetime(
        time_series.astype(str).str.strip(),
        format="%d/%m/%Y",
        errors="coerce",
    )
    if parsed.isna().any():
        # Fallback for any mixed day-first formats without crashing silently.
        fallback_mask = parsed.isna()
        parsed.loc[fallback_mask] = pd.to_datetime(
            time_series.loc[fallback_mask].astype(str).str.strip(),
            dayfirst=True,
            errors="coerce",
        )
    invalid_count = int(parsed.isna().sum())
    if invalid_count > 0:
        LOGGER.warning("Failed to parse %d Time values into dates.", invalid_count)
    return parsed


def prepare_finsen_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    merge_how: str = "left",
) -> pd.DataFrame:
    """Run the full FinSen merge, date-parsing, and text-cleaning pipeline.

    Args:
        raw_dir: Directory containing the two raw FinSen CSV files.
        output_path: Destination CSV path for the cleaned dataset.
        merge_how: Join strategy (``"left"`` keeps all timestamped rows; ``"inner"``
            keeps only rows present in both files).

    Returns:
        Cleaned dataframe written to ``output_path``.
    """
    ts_path = raw_dir / TIMESTAMP_FILENAME
    cat_path = raw_dir / CATEGORY_FILENAME

    df_ts_raw = load_csv(ts_path)
    df_cat_raw = load_csv(cat_path)

    required_ts_cols = {"Title", "Tag", "Time", "Content"}
    required_cat_cols = {"Title", "Tag", "Content", "Category"}
    if missing := required_ts_cols - set(df_ts_raw.columns):
        raise ValueError(f"{TIMESTAMP_FILENAME} missing required columns: {sorted(missing)}")
    if missing := required_cat_cols - set(df_cat_raw.columns):
        raise ValueError(f"{CATEGORY_FILENAME} missing required columns: {sorted(missing)}")

    df_ts, _ = audit_and_deduplicate(df_ts_raw, TIMESTAMP_FILENAME)
    df_cat, _ = audit_and_deduplicate(df_cat_raw, CATEGORY_FILENAME)

    merged = df_ts.merge(
        df_cat[MERGE_KEYS + ["Category"]],
        on=MERGE_KEYS,
        how=merge_how,
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched > 0:
        LOGGER.warning("Merge produced %d unmatched rows (how=%s).", unmatched, merge_how)
    else:
        LOGGER.info("Merge matched 100%% of %d rows cleanly on %s.", len(merged), MERGE_KEYS)

    merged["Category"] = merged["Category"].replace("", "Uncategorized").fillna("Uncategorized")
    merged = merged.drop(columns=["_merge"])

    # Parse Time (DD/MM/YYYY) into calendar fields.
    parsed_dates = parse_article_dates(merged["Time"])
    merged = merged.loc[parsed_dates.notna()].copy()
    parsed_dates = parsed_dates.loc[merged.index]

    merged["article_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    merged["year"] = parsed_dates.dt.year.astype("int64")
    merged["month"] = parsed_dates.dt.month.astype("int64")
    merged["day_of_week"] = parsed_dates.dt.day_name()

    # Clean Title, Tag, and Content fields.
    merged["title"] = merged["Title"].map(normalize_whitespace)
    merged["tag"] = merged["Tag"].map(normalize_whitespace)
    merged["category"] = merged["Category"].map(normalize_whitespace)
    merged["time_raw"] = merged["Time"].astype(str).str.strip()
    merged["content_clean"] = [
        clean_content(content, title, tag)
        for content, title, tag in zip(merged["Content"], merged["Title"], merged["Tag"])
    ]
    merged["char_count"] = merged["content_clean"].str.len().astype("int64")
    merged["word_count"] = merged["content_clean"].str.split().str.len().astype("int64")

    # Sort chronologically and assign a stable 1-indexed surrogate key.
    merged = merged.sort_values(
        by=["article_date", "category", "tag", "title"],
        kind="mergesort",
    ).reset_index(drop=True)
    merged.insert(0, "article_id", merged.index + 1)

    output_columns = [
        "article_id",
        "title",
        "tag",
        "category",
        "time_raw",
        "article_date",
        "year",
        "month",
        "day_of_week",
        "content_clean",
        "char_count",
        "word_count",
    ]
    clean_df = merged[output_columns]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path, index=False, encoding="utf-8")

    LOGGER.info(
        "Wrote %d cleaned rows to %s | date_range=%s to %s | categories=%d | tags=%d",
        len(clean_df),
        output_path,
        clean_df["article_date"].min(),
        clean_df["article_date"].max(),
        clean_df["category"].nunique(),
        clean_df["tag"].nunique(),
    )
    return clean_df


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Merge, deduplicate, parse dates, and clean the FinSen US dataset."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw FinSen CSV files (default: data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output CSV path (default: data/processed/finsen_clean.csv).",
    )
    parser.add_argument(
        "--how",
        choices=("left", "inner"),
        default="left",
        help="Merge strategy on ['Title', 'Tag', 'Content'] (default: left).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    prepare_finsen_dataset(raw_dir=args.raw_dir, output_path=args.output, merge_how=args.how)


if __name__ == "__main__":
    main()
