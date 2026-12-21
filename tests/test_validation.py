import pytest
import pandas as pd

from src.data.validation import validate_data


def test_missing_columns():

    df = pd.DataFrame({
        "Audience_ID": ["A001"]
    })

    with pytest.raises(ValueError):
        validate_data(df)