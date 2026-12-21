import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def safe_divide(numerator, denominator):
    """
    Perform division safely.
    """

    return numerator.div(
        denominator.replace(0, np.nan)
    )


def engineer_features(
    df: pd.DataFrame
) -> pd.DataFrame:

    logger.info("Starting feature engineering")

    df = df.copy()

    # Click Through Rate
    df["CTR"] = (
        safe_divide(
            df["Clicks"],
            df["Impressions"]
        ) * 100
    )

    # Conversion Rate
    df["Conversion_Rate"] = (
        safe_divide(
            df["Conversions"],
            df["Clicks"]
        ) * 100
    )

    # Video Completion Rate
    df["Video_Completion_Rate"] = (
        safe_divide(
            df["Video_100"],
            df["Video_Plays"]
        ) * 100
    )

    # Cost Per Click
    df["CPC"] = safe_divide(
        df["Media_Cost"],
        df["Clicks"]
    )

    # Cost Per Thousand Impressions
    df["CPM"] = (
        safe_divide(
            df["Media_Cost"],
            df["Impressions"]
        ) * 1000
    )

    # Cost Per Acquisition
    df["CPA"] = safe_divide(
        df["Media_Cost"],
        df["Conversions"]
    )

    # Return on Ad Spend
    df["ROAS"] = safe_divide(
        df["Revenue"],
        df["Media_Cost"]
    )

    logger.info("Feature engineering completed")

    return df