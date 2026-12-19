import yaml
from pathlib import Path

def load_config(config_path: str) -> dict:
    """
    Load YAML configuration file.
    """

    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration not found: {path}"
        )
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config