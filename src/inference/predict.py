import joblib
import pandas as pd

from pathlib import Path

from src.data.validation import validate_data
from src.features.engineering import engineer_features

from src.utils.logger import get_logger

logger = get_logger(__name__)


def predict_audience_segments(
    data_path: str,
    model_path: str,
    output_path: str
):

    logger.info("Starting prediction pipeline")

    # Load model bundle
    bundle = joblib.load(model_path)

    model = bundle["model"]
    features = bundle["features"]

    # Load new campaign data
    df = pd.read_csv(data_path)

    # Validate
    df = validate_data(df)

    # Feature engineering
    df = engineer_features(df)

    # Feature selection
    X = df[features]

    # Predict clusters
    df["Cluster"] = model.predict(X)

    # Save predictions
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    logger.info("Audience prediction completed")

    return df