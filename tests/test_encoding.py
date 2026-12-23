import numpy as np
import pandas as pd

from data.encoding import create_encoder, convert_to_dataframe, encode_target


def test_create_encoder_one_hot_encodes_categorical_columns(sample_X_y):
    X, _ = sample_X_y
    encoder = create_encoder(X)
    transformed = encoder.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > X.shape[1]


def test_create_encoder_ignores_unseen_categories(sample_X_y):
    X, _ = sample_X_y
    encoder = create_encoder(X)
    encoder.fit(X)
    new_row = X.iloc[[0]].copy()
    new_row.loc[new_row.index[0], "Contract"] = "New contract"
    transformed = encoder.transform(new_row)
    assert transformed.shape[0] == 1


def test_convert_to_dataframe_keeps_index_and_feature_names(sample_X_y):
    X, _ = sample_X_y
    encoder = create_encoder(X)
    transformed = encoder.fit_transform(X)
    result = convert_to_dataframe(encoder, transformed, original_index=X.index)
    assert list(result.index) == list(X.index)
    assert result.shape[1] == transformed.shape[1]
    assert all(isinstance(name, str) for name in result.columns)


def test_encode_target_maps_no_to_zero_and_yes_to_one():
    train = pd.Series(["No", "Yes", "No"])
    val = pd.Series(["Yes", "No"])
    test = pd.Series(["No", "Yes"])
    y_train, y_val, y_test = encode_target(train, val, test)
    assert y_train.tolist() == [0, 1, 0]
    assert y_val.tolist() == [1, 0]
    assert y_test.tolist() == [0, 1]


def test_encode_target_preserves_lengths():
    values = pd.Series(["No", "Yes", "No", "Yes"])
    encoded = encode_target(values, values.iloc[:2], values.iloc[2:])
    assert [len(part) for part in encoded] == [4, 2, 2]
