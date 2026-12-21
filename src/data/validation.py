import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [
    "Audience_ID",
    "Campaign_ID",
    "Platform",
    "Impressions",
    "Clicks",
    "Video_Plays",
    "Video_100",
    "Conversions",
    "Media_Cost",
    "Revenue",
    "Frequency"
]

def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate campaign dataset.
    """

    logger.info("Starting data validation")

    if df.empty:
        raise ValueError("Dataset is empty")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns:{missing_columns}"
        )

    if df["Audience_ID"].isna().any():
        raise ValueError("Audience_ID contains null values")

    if df["Audience_ID"].duplicated.any():
        raise ValueError("Duplicate Audience_ID records found")

    numeric_columns = [
        "Impressions",
        "Clicks",
        "Video_Plays",
        "Video_100",
        "Conversions",
        "Media_Cost",
        "Revenue",
        "Frequency"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    if df[numeric_columns].isna().any().any():
        raise ValueError(
            "Missing or invalid numeric values found"
        )

    if (df[numeric_columns] <0).any().any():
        raise ValueError(
            "Negative campaign metrics detected"
        )

    logger.info("Data validation completed")

    return df