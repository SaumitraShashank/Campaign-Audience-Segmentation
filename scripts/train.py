from src.utils.config import load_config

from src.pipelines.training_pipeline import (
    run_training_pipeline
)


def main():

    base_config = load_config("configs/base.yaml")
    model_config = load_config("configs/model.yaml")

    run_training_pipeline(

        data_path=base_config["paths"]["raw_data"],

        model_dir=base_config["paths"]["model_dir"],

        processed_dir=base_config["paths"]["processed_data"],

        features=model_config["features"],

        cluster_candidates=model_config["model"][
            "cluster_candidates"
        ],

        n_quantiles=model_config["preprocessing"][
            "n_quantiles"
        ],

        n_init=model_config["model"]["n_init"],

        max_iter=model_config["model"]["max_iter"],

        random_state=base_config["project"]["random_state"]

    )


if __name__ == "__main__":
    main()