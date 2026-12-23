from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path
import joblib
from data.encoding import create_encoder


def train_model(model, X_train, y_train):

    model.fit(X_train, y_train)

    return model


def get_models(X_train):
    models = {

        "Dummy": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": Pipeline([
            ("encoder", create_encoder(X_train)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "Random Forest": Pipeline([
            ("encoder", create_encoder(X_train)),
            ("model", RandomForestClassifier(
                n_estimators=100,
                n_jobs=-1,
                random_state=42
            ))
        ]),

        "KNN": Pipeline([
            ("encoder", create_encoder(X_train)),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=5,
                n_jobs=-1
            ))
        ]),

        "XGB": Pipeline([
            ("encoder", create_encoder(X_train)),
            ("model", XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42,
                eval_metric="logloss",
                n_jobs=-1
            ))
        ])
    }

    return models

def save_model(model, threshold, model_name:str):

    MODEL_DIR = Path(__file__).parent.parent.parent / "model"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_artifacts = {
        "model": model,
        "threshold": threshold
    }

    return joblib.dump(
        model_artifacts,
        MODEL_DIR / f"{model_name}.joblib"
    )