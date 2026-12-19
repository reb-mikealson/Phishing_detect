from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.features import FEATURE_COLUMNS, extract_features_df

DATA_PATH = Path("data/processed/urls_ready.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "phishing_model.joblib"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["url", "label"]).reset_index(drop=True)

    if "host" not in df.columns:
        df["host"] = df["url"].astype(str).str.lower()

    X = extract_features_df(df["url"])
    y = df["label"].astype(int)
    groups = df["host"].astype(str)

    # 5-fold grouped split -> use fold 0 as held-out evaluation split
    sgkf = StratifiedGroupKFold(n_splits=5)
    train_idx, test_idx = next(sgkf.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("Train rows:", len(X_train), "| Test rows:", len(X_test))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

    importances = (
        pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
        .sort_values(ascending=False)
        .head(10)
    )
    print("Top 10 features:\n", importances.round(4))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
        },
        MODEL_PATH,
    )
    print(f"\nSaved model artifact to {MODEL_PATH}")


if __name__ == "__main__":
    main()