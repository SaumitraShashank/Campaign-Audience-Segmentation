from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from src.preprocessing.transformer import create_preprocessor


def create_clustering_model(
    n_clusters: int,
    n_quantiles: int = 1000,
    n_init: int = 20,
    max_iter: int = 500,
    random_state: int = 42
) -> Pipeline:

    preprocessor = create_preprocessor(
        n_quantiles=n_quantiles,
        random_state=random_state
    )

    clustering_model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state
    )

    model_pipeline = Pipeline([

        ("preprocessor", preprocessor),

        ("clustering", clustering_model)

    ])

    return model_pipeline