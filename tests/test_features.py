import pandas as pd

from src.features.engineering import engineer_features


def test_feature_engineering():

    df = pd.DataFrame({

        "Clicks": [500],

        "Impressions": [10000],

        "Conversions": [50],

        "Video_100": [200],

        "Video_Plays": [1000],

        "Media_Cost": [10000],

        "Revenue": [50000]

    })

    result = engineer_features(df)

    assert round(result["CTR"].iloc[0], 2) == 5.00

    assert round(
        result["Conversion_Rate"].iloc[0], 2
    ) == 10.00

    assert round(
        result["Video_Completion_Rate"].iloc[0], 2
    ) == 20.00

    assert round(result["CPA"].iloc[0], 2) == 200.00

    assert round(result["ROAS"].iloc[0], 2) == 5.00