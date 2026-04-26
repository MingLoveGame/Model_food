#!/usr/bin/env python3
"""Run reproducible baseline and classic ML experiments for Model-Food.

The task is to predict total delivery duration in seconds from DoorDash-style
food-order data. This script trains a mean baseline plus several classic
regression models, evaluates them on a fixed hold-out split, writes result
tables/figures, and scores the provided data_to_predict.json file.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/model_food_mpl_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/model_food_xdg_cache")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


RANDOM_STATE = 42
TARGET_COL = "duration_seconds"

BASE_NUMERIC_FEATURES = [
    "total_items",
    "subtotal",
    "num_distinct_items",
    "min_item_price",
    "max_item_price",
    "total_onshift_dashers",
    "total_busy_dashers",
    "total_outstanding_orders",
    "estimated_order_place_duration",
    "estimated_store_to_consumer_driving_duration",
]

NEGATIVE_TO_MISSING = [
    "min_item_price",
    "total_onshift_dashers",
    "total_busy_dashers",
    "total_outstanding_orders",
]

ENGINEERED_NUMERIC_FEATURES = [
    "created_hour",
    "created_dayofweek",
    "created_month",
    "is_weekend",
    "shift_id",
    "avg_item_price",
    "price_range",
    "max_min_price_ratio",
    "busy_ratio",
    "free_dashers",
    "free_dashers_per_order",
    "outstanding_per_onshift",
]

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

CATEGORICAL_FEATURES = [
    "market_id",
    "store_id",
    "store_primary_category",
    "order_protocol",
]

RAW_FEATURES = [
    "created_at",
    "market_id",
    "store_id",
    "store_primary_category",
    "order_protocol",
] + BASE_NUMERIC_FEATURES


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    out = numerator / denominator.replace({0: np.nan})
    return out.replace([np.inf, -np.inf], np.nan)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create task-specific time, price, and dasher-load features."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        for col in BASE_NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in NEGATIVE_TO_MISSING:
            df.loc[df[col] < 0, col] = np.nan

        busy = df["total_busy_dashers"]
        onshift = df["total_onshift_dashers"]
        df["total_onshift_dashers"] = np.where(
            busy.notna() & onshift.notna() & (busy > onshift), busy, onshift
        )

        created_at = pd.to_datetime(df["created_at"], errors="coerce")
        df["created_hour"] = created_at.dt.hour
        df["created_dayofweek"] = created_at.dt.dayofweek
        df["created_month"] = created_at.dt.month
        df["is_weekend"] = created_at.dt.dayofweek.isin([5, 6]).astype(float)
        hour = df["created_hour"]
        df["shift_id"] = np.select(
            [
                (hour > 6) & (hour < 12),
                (hour >= 12) & (hour <= 17),
                (hour > 17) & (hour < 24),
            ],
            [1, 2, 3],
            default=4,
        )

        total_items = df["total_items"].replace({0: np.nan})
        min_price = df["min_item_price"]
        max_price = df["max_item_price"]
        onshift = pd.Series(df["total_onshift_dashers"], index=df.index)
        busy = pd.Series(df["total_busy_dashers"], index=df.index)
        outstanding = df["total_outstanding_orders"]

        df["avg_item_price"] = safe_divide(df["subtotal"], total_items)
        df["price_range"] = max_price - min_price
        df["max_min_price_ratio"] = safe_divide(max_price, min_price)
        df["busy_ratio"] = safe_divide(busy, onshift)
        df["free_dashers"] = onshift - busy
        df["free_dashers_per_order"] = safe_divide(onshift - busy, outstanding)
        df["outstanding_per_onshift"] = safe_divide(outstanding, onshift)

        for col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype("object").where(df[col].notna(), "missing")
            df[col] = df[col].astype(str)

        return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_sparse_preprocessor() -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return Pipeline(
        [
            ("features", FeatureEngineer()),
            (
                "columns",
                ColumnTransformer(
                    [
                        ("num", numeric, NUMERIC_FEATURES),
                        ("cat", categorical, CATEGORICAL_FEATURES),
                    ],
                    sparse_threshold=0.3,
                ),
            ),
        ]
    )


def make_ordinal_preprocessor() -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", FeatureEngineer()),
            (
                "columns",
                ColumnTransformer(
                    [
                        ("num", numeric, NUMERIC_FEATURES),
                        ("cat", categorical, CATEGORICAL_FEATURES),
                    ],
                    sparse_threshold=0.0,
                ),
            ),
        ]
    )


def make_models() -> List[Tuple[str, Pipeline]]:
    return [
        (
            "Baseline_Mean",
            Pipeline(
                [
                    ("prep", make_ordinal_preprocessor()),
                    ("model", DummyRegressor(strategy="mean")),
                ]
            ),
        ),
        (
            "Ridge_OneHot",
            Pipeline(
                [
                    ("prep", make_sparse_preprocessor()),
                    ("model", Ridge(alpha=15.0, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "SGD_ElasticNet_OneHot",
            Pipeline(
                [
                    ("prep", make_sparse_preprocessor()),
                    (
                        "model",
                        SGDRegressor(
                            loss="squared_error",
                            penalty="elasticnet",
                            alpha=1e-5,
                            l1_ratio=0.15,
                            max_iter=2500,
                            tol=1e-3,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "DecisionTree",
            Pipeline(
                [
                    ("prep", make_ordinal_preprocessor()),
                    (
                        "model",
                        DecisionTreeRegressor(
                            max_depth=18,
                            min_samples_leaf=30,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "OriginalRF_Reproduction",
            Pipeline(
                [
                    ("prep", make_ordinal_preprocessor()),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=50,
                            max_depth=11,
                            max_features=12,
                            min_samples_leaf=2,
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "RandomForest",
            Pipeline(
                [
                    ("prep", make_ordinal_preprocessor()),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=80,
                            max_depth=18,
                            min_samples_leaf=8,
                            max_features=0.75,
                            max_samples=0.85,
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "ExtraTrees",
            Pipeline(
                [
                    ("prep", make_ordinal_preprocessor()),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=100,
                            max_depth=22,
                            min_samples_leaf=8,
                            max_features=0.85,
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "GradientBoosting",
            Pipeline(
                [
                    ("prep", make_ordinal_preprocessor()),
                    (
                        "model",
                        GradientBoostingRegressor(
                            n_estimators=140,
                            learning_rate=0.05,
                            max_depth=4,
                            subsample=0.85,
                            max_features=0.85,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "HistGradientBoosting",
            Pipeline(
                [
                    ("prep", make_ordinal_preprocessor()),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            max_iter=260,
                            learning_rate=0.045,
                            max_leaf_nodes=31,
                            l2_regularization=0.05,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
    ]


def load_training_data(data_path: Path) -> Tuple[pd.DataFrame, pd.Series, Dict[str, float]]:
    df = pd.read_csv(
        data_path,
        parse_dates=["created_at", "actual_delivery_time"],
    )
    duration = (df["actual_delivery_time"] - df["created_at"]).dt.total_seconds()
    original_rows = len(df)
    valid_mask = duration.notna() & (duration > 0) & (duration <= 3 * 60 * 60)
    df = df.loc[valid_mask].copy()
    duration = duration.loc[valid_mask].astype(float)

    metadata = {
        "original_rows": float(original_rows),
        "model_rows": float(len(df)),
        "removed_rows": float(original_rows - len(df)),
        "target_mean": float(duration.mean()),
        "target_median": float(duration.median()),
        "target_std": float(duration.std()),
        "target_min": float(duration.min()),
        "target_max": float(duration.max()),
    }
    return df[RAW_FEATURES], duration, metadata


def read_prediction_json(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise ValueError(f"Expected one JSON file in {zip_path}, found {names}")
        with zf.open(names[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8")
            rows = [json.loads(line) for line in text if line.strip()]
    return pd.DataFrame(rows)


def metrics_for(y_true: pd.Series, pred: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=float)
    clipped = np.clip(pred, 0, None)
    return {
        "RMSE": math.sqrt(mean_squared_error(y_true, pred)),
        "MAE": mean_absolute_error(y_true, pred),
        "R2": r2_score(y_true, pred),
        "RMSLE": math.sqrt(mean_squared_log_error(y_true, clipped)),
    }


def plot_target_distribution(y: pd.Series, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    ax.hist(y, bins=80, color="#2f6f73", alpha=0.88)
    ax.axvline(y.mean(), color="#c94f3d", linewidth=1.8, label="mean")
    ax.axvline(y.median(), color="#433878", linewidth=1.8, label="median")
    ax.set_title("Delivery duration distribution")
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Orders")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_model_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    ordered = metrics.sort_values("RMSE", ascending=True)
    colors = ["#2f6f73" if name != "Baseline_Mean" else "#9b9b9b" for name in ordered["model"]]
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=160)
    ax.barh(ordered["model"], ordered["RMSE"], color=colors)
    ax.invert_yaxis()
    ax.set_title("Hold-out RMSE by model")
    ax.set_xlabel("RMSE (seconds, lower is better)")
    for idx, val in enumerate(ordered["RMSE"]):
        ax.text(val + 8, idx, f"{val:.1f}", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def ordinal_feature_names() -> List[str]:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES


def save_permutation_importance(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    artifacts_dir: Path,
) -> None:
    sample_size = min(5000, len(X_test))
    X_sample = X_test.sample(sample_size, random_state=RANDOM_STATE)
    y_sample = y_test.loc[X_sample.index]

    result = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="neg_root_mean_squared_error",
        n_repeats=4,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    names = RAW_FEATURES
    imp = pd.DataFrame(
        {
            "feature": names,
            "importance_rmse_seconds": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("importance_rmse_seconds", ascending=False)
    imp.to_csv(artifacts_dir / "permutation_importance.csv", index=False)

    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    ax.barh(top["feature"], top["importance_rmse_seconds"], color="#b35c44")
    ax.set_title("Permutation importance of the best model")
    ax.set_xlabel("RMSE increase after permutation (seconds)")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "permutation_importance.png")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    project_dir = Path(__file__).resolve().parent
    artifacts_dir = project_dir / args.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    X, y, metadata = load_training_data(project_dir / "historical_data.zip")
    plot_target_distribution(y, artifacts_dir / "target_distribution.png")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
    )

    metrics_rows = []
    fitted_models: Dict[str, Pipeline] = {}

    print(f"Rows used for modeling: {len(X):,}; train={len(X_train):,}; test={len(X_test):,}")
    print(f"Target mean={y.mean():.2f}s; std={y.std():.2f}s")

    for name, model in make_models():
        print(f"\nTraining {name} ...", flush=True)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        pred = model.predict(X_test)
        row = {"model": name, "fit_seconds": fit_seconds, **metrics_for(y_test, pred)}
        metrics_rows.append(row)
        fitted_models[name] = model
        print(
            f"{name}: RMSE={row['RMSE']:.3f}, MAE={row['MAE']:.3f}, "
            f"R2={row['R2']:.4f}, RMSLE={row['RMSLE']:.4f}, "
            f"fit={fit_seconds:.1f}s"
        )

    metrics = pd.DataFrame(metrics_rows).sort_values("RMSE", ascending=True)
    baseline_rmse = metrics.loc[metrics["model"] == "Baseline_Mean", "RMSE"].iloc[0]
    metrics["rmse_improvement_vs_baseline_pct"] = (
        (baseline_rmse - metrics["RMSE"]) / baseline_rmse * 100.0
    )
    metrics.to_csv(artifacts_dir / "model_food_metrics.csv", index=False)
    plot_model_comparison(metrics, artifacts_dir / "model_rmse_comparison.png")

    best_name = metrics.iloc[0]["model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, artifacts_dir / "best_model.joblib")

    save_permutation_importance(best_model, X_test, y_test, artifacts_dir)

    prediction_df = read_prediction_json(project_dir / "data_to_predict.zip")
    prediction_features = prediction_df[RAW_FEATURES]
    predicted_seconds = np.clip(best_model.predict(prediction_features), 0, None)
    scored = pd.DataFrame(
        {
            "delivery_id": prediction_df["delivery_id"],
            "predicted_delivery_seconds": predicted_seconds,
        }
    )
    scored.to_csv(artifacts_dir / "Scored_Output_best_model.tsv", sep="\t", index=False)

    metadata.update(
        {
            "train_rows": float(len(X_train)),
            "test_rows": float(len(X_test)),
            "test_size": float(args.test_size),
            "best_model": str(best_name),
            "best_rmse": float(metrics.iloc[0]["RMSE"]),
            "baseline_rmse": float(baseline_rmse),
            "prediction_rows": float(len(scored)),
        }
    )
    with open(artifacts_dir / "run_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    print("\nSaved artifacts:")
    for path in sorted(artifacts_dir.iterdir()):
        if path.is_file():
            print(f"  {path.relative_to(project_dir)}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--artifacts-dir", default="artifacts")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
