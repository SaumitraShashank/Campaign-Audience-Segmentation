import pandas as pd


def generate_cluster_profile(
    df: pd.DataFrame
) -> pd.DataFrame:

    profile = df.groupby("Cluster").agg(

        Audience_Count=("Audience_ID", "count"),

        Impressions=("Impressions", "sum"),

        Clicks=("Clicks", "sum"),

        Conversions=("Conversions", "sum"),

        Video_Plays=("Video_Plays", "sum"),

        Video_100=("Video_100", "sum"),

        Media_Cost=("Media_Cost", "sum"),

        Revenue=("Revenue", "sum"),

        Frequency=("Frequency", "mean")

    )

    # Recalculate weighted KPIs from aggregated totals

    profile["CTR"] = (
        profile["Clicks"] /
        profile["Impressions"].replace(0, float("nan"))
    ) * 100

    profile["Conversion_Rate"] = (
        profile["Conversions"] /
        profile["Clicks"].replace(0, float("nan"))
    ) * 100

    profile["Video_Completion_Rate"] = (
        profile["Video_100"] /
        profile["Video_Plays"].replace(0, float("nan"))
    ) * 100

    profile["CPA"] = (
        profile["Media_Cost"] /
        profile["Conversions"].replace(0, float("nan"))
    )

    profile["ROAS"] = (
        profile["Revenue"] /
        profile["Media_Cost"].replace(0, float("nan"))
    )

    return profile.round(2)