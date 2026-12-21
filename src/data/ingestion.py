import pandas as pd
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load campaign dataset.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found:{path}"
        )

    logger.info("Loading campaign dataset")

    df = pd.read_csv(path)

    logger.info(
        f"Dataset loaded successfully:{df.shape}"
    )

    return df