from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "data" / "predictions"


def build_preprocessor(columns: list[str]) -> ColumnTransformer:
    categorical = ["channel"]
    numeric = [c for c in columns if c not in categorical]
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


def model_registry() -> dict[str, object]:
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logreg_balanced": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "rf_balanced": RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
        ),
        "hgb": HistGradientBoostingClassifier(
            random_state=42,
            max_depth=6,
            learning_rate=0.05,
        ),
    }


def score_model(pipe: Pipeline, x_valid: pd.DataFrame, y_valid: pd.Series) -> dict:
    if hasattr(pipe.named_steps["model"], "predict_proba"):
        scores = pipe.predict_proba(x_valid)[:, 1]
    elif hasattr(pipe.named_steps["model"], "decision_function"):
        raw = pipe.decision_function(x_valid)
        scores = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
    else:
        scores = pipe.predict(x_valid)

    best = None
    for i in range(5, 96):
        threshold = i / 100
        preds = (scores >= threshold).astype(int)
        f1 = f1_score(y_valid, preds, zero_division=0)
        if best is None or f1 > best["f1"]:
            best = {"threshold": threshold, "f1": f1, "preds": preds}

    preds = best["preds"]
    return {
        "threshold": round(best["threshold"], 2),
        "f1": round(f1_score(y_valid, preds, zero_division=0), 4),
        "precision": round(precision_score(y_valid, preds, zero_division=0), 4),
        "recall": round(recall_score(y_valid, preds, zero_division=0), 4),
        "accuracy": round(accuracy_score(y_valid, preds), 4),
        "pr_auc": round(average_precision_score(y_valid, scores), 4),
        "roc_auc": round(roc_auc_score(y_valid, scores), 4),
        "confusion_matrix": confusion_matrix(y_valid, preds).tolist(),
    }


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv")

    x = train.drop(columns=["anomaly", "id"])
    y = train["anomaly"]
    x_test = test.drop(columns=["id"])

    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    pre = build_preprocessor(list(x.columns))
    holdout_results = []

    for name, model in model_registry().items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        pipe.fit(x_train, y_train)
        metrics = score_model(pipe, x_valid, y_valid)
        holdout_results.append({"model": name, **metrics})

    holdout_results = sorted(holdout_results, key=lambda row: row["f1"], reverse=True)
    (PROCESSED / "model_results_no_id.json").write_text(
        json.dumps(holdout_results, indent=2), encoding="utf-8"
    )

    cv_rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in model_registry().items():
        if name == "dummy_most_frequent":
            continue
        pipe = Pipeline([("pre", pre), ("model", model)])
        scores = cross_validate(
            pipe,
            x,
            y,
            cv=cv,
            scoring=["f1", "precision", "recall", "average_precision", "roc_auc"],
            n_jobs=-1,
        )
        cv_rows.append(
            {
                "model": name,
                "f1_mean": round(scores["test_f1"].mean(), 4),
                "f1_std": round(scores["test_f1"].std(), 4),
                "precision_mean": round(scores["test_precision"].mean(), 4),
                "recall_mean": round(scores["test_recall"].mean(), 4),
                "pr_auc_mean": round(scores["test_average_precision"].mean(), 4),
                "roc_auc_mean": round(scores["test_roc_auc"].mean(), 4),
            }
        )

    (PROCESSED / "cv_results_no_id.json").write_text(
        json.dumps(cv_rows, indent=2), encoding="utf-8"
    )

    best_threshold = holdout_results[0]["threshold"]
    best_model = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    final_pipe = Pipeline([("pre", pre), ("model", best_model)])
    final_pipe.fit(x, y)
    test_scores = final_pipe.predict_proba(x_test)[:, 1]
    test_pred = (test_scores >= best_threshold).astype(int)

    submission = pd.DataFrame({"id": test["id"], "anomaly": test_pred})
    submission.to_csv(PREDICTIONS / "submission_rf_threshold_049_no_id.csv", index=False)
    (PREDICTIONS / "test_scores_rf_threshold_049_no_id.json").write_text(
        json.dumps(
            {
                "threshold": best_threshold,
                "positive_predictions": int(test_pred.sum()),
                "total_rows": int(len(test_pred)),
                "mean_score": float(test_scores.mean()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
