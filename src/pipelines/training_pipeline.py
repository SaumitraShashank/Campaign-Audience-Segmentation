from pathlib import Path
import joblib

from src.data.ingestion import load_data
from src.data.validation import validate_data

from src.features.engineering import engineer_features

from src.models.evaluation import evaluate_clusters
from src.models.clustering import create_clustering_model
from src.models.profiling import generate_cluster_profile

from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_training_pipeline(
    data_path: str,
    model_dir: str,
    processed_dir: str,
    features: list,
    cluster_candidates: list,
    n_quantiles: int = 1000,
    n_init: int = 20,
    max_iter: int = 500,
    random_state: int = 42
):

    logger.info("Starting training pipeline")

    # 1. Data ingestion
    df = load_data(data_path)

    # 2. Data validation
    df = validate_data(df)

    # 3. Feature engineering
    df = engineer_features(df)

    # 4. Select model features
    X = df[features]

    if len(X) <= max(cluster_candidates):
        raise ValueError(
            "Not enough observations for cluster evaluation"
        )

    # 5. Evaluate different cluster counts
    evaluation_results = evaluate_clusters(
        X,
        cluster_candidates,
        n_quantiles=n_quantiles,
        random_state=random_state
    )

    logger.info(
        f"Evaluation results:\n{evaluation_results}"
    )

    # 6. Select cluster count using silhouette score
    best_k = int(
        evaluation_results
        .sort_values("silhouette_score", ascending=False)
        .iloc[0]["n_clusters"]
    )

    logger.info(f"Selected cluster count: {best_k}")

    # 7. Train final model
    model = create_clustering_model(
        n_clusters=best_k,
        n_quantiles=n_quantiles,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state
    )

    df["Cluster"] = model.fit_predict(X)

    # 8. Cluster profiling
    profile = generate_cluster_profile(df)

    # 9. Create directories
    model_path = Path(model_dir)
    output_path = Path(processed_dir)

    model_path.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(parents=True, exist_ok=True)

    # 10. Save model bundle
    bundle = {
        "model": model,
        "features": features,
        "cluster_count": best_k,
        "random_state": random_state
    }

    joblib.dump(
        bundle,
        model_path / "audience_segmentation.pkl"
    )

    # 11. Save outputs
    df.to_csv(
        output_path / "audience_segments.csv",
        index=False
    )

    profile.to_csv(
        output_path / "cluster_profiles.csv"
    )

    evaluation_results.to_csv(
        output_path / "model_evaluation.csv",
        index=False
    )

    logger.info("Training pipeline completed successfully")

    return model, profile, evaluation_results