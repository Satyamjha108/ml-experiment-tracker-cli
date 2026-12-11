"""End-to-end tabular ML pipeline with automated preprocessing, CV, and tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class ModelResult:
    name: str
    cv_roc_auc: float
    test_roc_auc: float
    test_pr_auc: float
    best_params: dict[str, Any]
    fpr: list[float]
    tpr: list[float]
    precision: list[float]
    recall: list[float]


def build_synthetic_dataset(n_samples: int = 400, random_state: int = 42) -> pd.DataFrame:
    """Create a reproducible tabular classification dataset."""
    x, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        n_redundant=2,
        random_state=random_state,
    )
    cols = [f"feature_{i}" for i in range(x.shape[1])]
    df = pd.DataFrame(x, columns=cols)
    df["segment"] = np.where(df["feature_0"] > 0, "A", "B")
    df["target"] = y
    return df


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    """Automated numeric + categorical preprocessing."""
    num_cols = x.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in x.columns if c not in num_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def run_experiments(
    df: pd.DataFrame,
    target_col: str = "target",
    cv_folds: int = 3,
    random_state: int = 42,
) -> list[ModelResult]:
    """Train, cross-validate, tune, and evaluate baseline models."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    x = df.drop(columns=[target_col])
    y = df[target_col]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=random_state
    )

    candidates: list[tuple[str, Any, dict[str, list[Any]]]] = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=500, random_state=random_state),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        (
            "RandomForest",
            RandomForestClassifier(random_state=random_state),
            {"model__n_estimators": [40, 80], "model__max_depth": [4, 8]},
        ),
        (
            "GradientBoosting",
            GradientBoostingClassifier(random_state=random_state),
            {"model__n_estimators": [40, 80], "model__learning_rate": [0.05, 0.1]},
        ),
    ]

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    results: list[ModelResult] = []

    for name, estimator, param_grid in candidates:
        pipe = Pipeline([("prep", build_preprocessor(x_train)), ("model", estimator)])
        search = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="roc_auc", n_jobs=1)
        search.fit(x_train, y_train)

        best_model = search.best_estimator_
        cv_scores = cross_val_score(best_model, x_train, y_train, cv=cv, scoring="roc_auc")
        probs = best_model.predict_proba(x_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)

        results.append(
            ModelResult(
                name=name,
                cv_roc_auc=round(float(cv_scores.mean()), 4),
                test_roc_auc=round(float(roc_auc_score(y_test, probs)), 4),
                test_pr_auc=round(float(average_precision_score(y_test, probs)), 4),
                best_params=search.best_params_,
                fpr=fpr.tolist(),
                tpr=tpr.tolist(),
                precision=prec.tolist(),
                recall=rec.tolist(),
            )
        )

    results.sort(key=lambda r: r.test_roc_auc, reverse=True)
    return results
