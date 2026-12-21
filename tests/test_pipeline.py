import numpy as np
import pandas as pd

from src.models.clustering import create_clustering_model


def test_clustering_pipeline():

    X = pd.DataFrame(
        np.random.default_rng(42).normal(
            size=(100, 6)
        ),
        columns=[
            "CTR",
            "Conversion_Rate",
            "Video_Completion_Rate",
            "CPC",
            "CPM",
            "Frequency"
        ]
    )

    model = create_clustering_model(
        n_clusters=3,
        n_quantiles=100,
        random_state=42
    )

    labels = model.fit_predict(X)

    assert len(labels) == 100

    assert len(set(labels)) >= 2

    predictions = model.predict(X)

    assert len(predictions) == 100