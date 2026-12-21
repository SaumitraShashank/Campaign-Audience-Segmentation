import pandas as pd

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from src.models.clustering import create_clustering_model


def evaluate_clusters(
    X: pd.DataFrame,
    cluster_candidates: list,
    n_quantiles: int = 1000,
    random_state: int = 42
) -> pd.DataFrame:

    results = []

    for k in cluster_candidates:

        model = create_clustering_model(
            n_clusters=k,
            n_quantiles=n_quantiles,
            random_state=random_state
        )

        labels = model.fit_predict(X)

        transformed_X = (
            model.named_steps["preprocessor"]
            .transform(X)
        )

        results.append({

            "n_clusters": k,

            "inertia": (
                model.named_steps["clustering"].inertia_
            ),

            "silhouette_score": silhouette_score(
                transformed_X,
                labels
            ),

            "davies_bouldin_score": davies_bouldin_score(
                transformed_X,
                labels
            ),

            "calinski_harabasz_score": calinski_harabasz_score(
                transformed_X,
                labels
            )

        })

    return pd.DataFrame(results)