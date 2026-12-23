import pandas as pd

from data.split import splitter


def test_splitter_returns_six_objects(raw_telco_like_data):
    data = pd.concat([raw_telco_like_data] * 50, ignore_index=True)
    result = splitter(data, target_col="Churn")
    assert len(result) == 6


def test_splitter_keeps_target_out_of_features(raw_telco_like_data):
    data = pd.concat([raw_telco_like_data] * 50, ignore_index=True)
    X_train, X_val, X_test, *_ = splitter(data, target_col="Churn")
    for X in (X_train, X_val, X_test):
        assert "Churn" not in X.columns


def test_splitter_preserves_row_counts(raw_telco_like_data):
    data = pd.concat([raw_telco_like_data] * 50, ignore_index=True)
    X_train, X_val, X_test, y_train, y_val, y_test = splitter(data, target_col="Churn")
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_val) + len(X_test) == len(data)


def test_splitter_has_no_index_overlap(raw_telco_like_data):
    data = pd.concat([raw_telco_like_data] * 50, ignore_index=True)
    X_train, X_val, X_test, *_ = splitter(data, target_col="Churn")
    train_ids, val_ids, test_ids = map(set, (X_train.index, X_val.index, X_test.index))
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_splitter_approximately_respects_requested_sizes(raw_telco_like_data):
    data = pd.concat([raw_telco_like_data] * 100, ignore_index=True)
    X_train, X_val, X_test, *_ = splitter(data, target_col="Churn", testSize=0.15, valSize=0.15)
    total = len(data)
    assert abs(len(X_train) / total - 0.70) < 0.02
    assert abs(len(X_val) / total - 0.15) < 0.02
    assert abs(len(X_test) / total - 0.15) < 0.02
