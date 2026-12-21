from src.inference.predict import (
    predict_audience_segments
)


def main():

    predictions = predict_audience_segments(

        data_path="data/raw/new_campaign_data.csv",

        model_path="models/audience_segmentation.pkl",

        output_path="data/predictions/audience_predictions.csv"

    )

    print(predictions[[
        "Audience_ID",
        "Campaign_ID",
        "Cluster"
    ]].head())


if __name__ == "__main__":
    main()