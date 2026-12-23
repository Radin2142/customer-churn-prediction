import pandas as pd

from data.data_processing import preprocess_data


def test_preprocess_data_removes_customer_id(raw_telco_like_data):
    result = preprocess_data(raw_telco_like_data.copy())
    assert "customerID" not in result.columns


def test_preprocess_data_converts_total_charges_to_numeric(raw_telco_like_data):
    result = preprocess_data(raw_telco_like_data.copy())
    assert pd.api.types.is_numeric_dtype(result["TotalCharges"])
    assert result.loc[1, "TotalCharges"] == 660.0


def test_preprocess_data_replaces_blank_total_charges_with_zero(raw_telco_like_data):
    result = preprocess_data(raw_telco_like_data.copy())
    assert result.loc[2, "TotalCharges"] == 0


def test_preprocess_data_preserves_other_columns(raw_telco_like_data):
    result = preprocess_data(raw_telco_like_data.copy())
    for column in ["tenure", "MonthlyCharges", "Contract", "Churn"]:
        assert column in result.columns
