from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

def create_encoder(X_train):

    categorical_cols = X_train.select_dtypes(include=["object", "string", "category"]).columns

    encoder = ColumnTransformer(
        transformers=[
            ("", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_cols)
        ],
        remainder="passthrough"
    )

    return encoder


def convert_to_dataframe(encoder, X_transformed, original_index=None):

    feature_names = encoder.get_feature_names_out()

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()


    return pd.DataFrame(
        X_transformed,
        columns=feature_names,
        index=original_index
    )

def encode_target(y_train, y_val, y_test):

    mapping = {
        "No": 0,
        "Yes": 1
    }

    y_train = y_train.map(mapping)
    y_test = y_test.map(mapping)
    y_val = y_val.map(mapping)

    return y_train, y_val, y_test