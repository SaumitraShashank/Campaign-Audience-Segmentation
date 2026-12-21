from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    QuantileTransformer,
    RobustScaler
)

from sklearn.pipeline import Pipeline


def create_preprocessor(
    n_quantiles: int = 1000,
    random_state: int = 42
) -> Pipeline:

    preprocessing_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "quantile",
            QuantileTransformer(
                n_quantiles=n_quantiles,
                output_distribution="normal",
                random_state=random_state
            )
        ),

        (
            "scaler",
            RobustScaler()
        )

    ])

    return preprocessing_pipeline