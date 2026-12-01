"""Train a podium classifier and save the model + metrics."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import (CATEGORICAL, DATA_PATH, MODEL_PATH, NUMERIC,
                    RANDOM_STATE, REPORT_PATH, TARGET)


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = Pipeline([
        ("prep", pre),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=8,
                                       class_weight="balanced",
                                       random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    report = (f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}\n\n"
              f"Confusion matrix:\n{confusion_matrix(y_test, pred)}\n\n"
              f"{classification_report(y_test, pred, target_names=['no podium', 'podium'])}")

    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    report += "\nTop features:\n" + imp.sort_values(ascending=False).head(6).round(3).to_string()

    print(report)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(report)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
