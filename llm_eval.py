"""Evaluation utilities for LLM biology benchmark response JSONL files.

Works with outputs from llm_benchmark_runner.py. The module is deliberately
metric-extensible: add a metric function with register_metric(...), then call
run_evaluation(...).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# I/O and canonicalisation
# -----------------------------------------------------------------------------


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_results(path: str | Path) -> pd.DataFrame:
    rows = read_jsonl(path)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No responses found in {path!s}")
    return prepare_results_df(df)


def canonicalize_answer(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip().lower()


def prepare_results_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    required = {"gold_answer", "pred_answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "task_type" not in df.columns:
        df["task_type"] = "unknown"
    if "model_name" not in df.columns:
        df["model_name"] = "unknown"

    df["gold_norm"] = df["gold_answer"].map(canonicalize_answer)
    df["pred_norm"] = df["pred_answer"].map(canonicalize_answer)
    df["correct"] = df["gold_norm"] == df["pred_norm"]
    df["is_invalid"] = df["pred_norm"].isin({"__invalid__", "parse_error", ""})
    return df


# -----------------------------------------------------------------------------
# Metric registry
# -----------------------------------------------------------------------------


MetricFn = Callable[[pd.DataFrame], Dict[str, float]]
METRIC_REGISTRY: Dict[str, MetricFn] = {}


def register_metric(name: str, fn: MetricFn, overwrite: bool = False) -> None:
    """Register a metric function.

    The function should accept a prepared DataFrame and return a dictionary of
    scalar metric names to values.
    """

    if name in METRIC_REGISTRY and not overwrite:
        raise ValueError(f"Metric {name!r} already registered. Use overwrite=True.")
    METRIC_REGISTRY[name] = fn


def accuracy_metric(df: pd.DataFrame) -> Dict[str, float]:
    return {"accuracy": float(df["correct"].mean()) if len(df) else np.nan}


def invalid_rate_metric(df: pd.DataFrame) -> Dict[str, float]:
    return {"invalid_rate": float(df["is_invalid"].mean()) if len(df) else np.nan}


def idk_rate_metric(df: pd.DataFrame) -> Dict[str, float]:
    if len(df) == 0:
        return {"pred_idk_rate": np.nan, "gold_idk_rate": np.nan}
    return {
        "pred_idk_rate": float((df["pred_norm"] == "idk").mean()),
        "gold_idk_rate": float((df["gold_norm"] == "idk").mean()),
    }


def classification_metrics(
    df: pd.DataFrame,
    labels: Sequence[str] = ("yes", "no", "idk"),
) -> Dict[str, float]:
    """Precision/recall/F1 per label plus macro-F1.

    Invalid predictions are treated as their own incorrect class and therefore
    reduce recall for the true class. They do not contribute to any valid-label
    true positives.
    """

    out: Dict[str, float] = {}

    f1_values: List[float] = []
    precisions: List[float] = []
    recalls: List[float] = []

    for label in labels:
        gold_pos = df["gold_norm"] == label
        pred_pos = df["pred_norm"] == label

        tp = int((gold_pos & pred_pos).sum())
        fp = int((~gold_pos & pred_pos).sum())
        fn = int((gold_pos & ~pred_pos).sum())

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        support = int(gold_pos.sum())
        pred_count = int(pred_pos.sum())

        out[f"{label}_precision"] = float(precision)
        out[f"{label}_recall"] = float(recall)
        out[f"{label}_f1"] = float(f1)
        out[f"{label}_support"] = float(support)
        out[f"{label}_pred_count"] = float(pred_count)

        f1_values.append(f1)
        precisions.append(precision)
        recalls.append(recall)

    out["macro_precision"] = float(np.mean(precisions)) if precisions else np.nan
    out["macro_recall"] = float(np.mean(recalls)) if recalls else np.nan
    out["macro_f1"] = float(np.mean(f1_values)) if f1_values else np.nan
    return out


def class_balance_metric(df: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, float] = {}
    n = len(df)
    if n == 0:
        return out
    for col, prefix in [("gold_norm", "gold"), ("pred_norm", "pred")]:
        counts = df[col].value_counts(normalize=True)
        for label, frac in counts.items():
            safe_label = str(label).replace(" ", "_").replace("/", "_")
            out[f"{prefix}_frac_{safe_label}"] = float(frac)
    return out


register_metric("accuracy", accuracy_metric)
register_metric("invalid_rate", invalid_rate_metric)
register_metric("idk_rate", idk_rate_metric)
register_metric("classification", classification_metrics)
register_metric("class_balance", class_balance_metric)


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------


def compute_metric_row(
    df: pd.DataFrame,
    metric_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute one row of metrics for a prepared DataFrame."""

    if metric_names is None:
        metric_names = list(METRIC_REGISTRY.keys())

    row: Dict[str, Any] = {"n": int(len(df))}
    for metric_name in metric_names:
        fn = METRIC_REGISTRY[metric_name]
        row.update(fn(df))
    return row


def evaluate_overall(
    df: pd.DataFrame,
    metric_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    row = compute_metric_row(df, metric_names=metric_names)
    return pd.DataFrame([row])


def evaluate_by_group(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_names: Optional[Sequence[str]] = None,
    min_n: int = 1,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for keys, sub in df.groupby(list(group_cols), dropna=False):
        if len(sub) < min_n:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: key for col, key in zip(group_cols, keys)}
        row.update(compute_metric_row(sub, metric_names=metric_names))
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    sort_cols = [c for c in ["accuracy", "macro_f1", "n"] if c in out.columns]
    if sort_cols:
        ascending = [False if c != "n" else False for c in sort_cols]
        out = out.sort_values(sort_cols, ascending=ascending)
    return out.reset_index(drop=True)


def confusion_matrix_df(
    df: pd.DataFrame,
    labels: Sequence[str] = ("yes", "no", "idk", "__invalid__"),
) -> pd.DataFrame:
    """Return a gold x predicted confusion matrix."""

    pred = df["pred_norm"].where(~df["is_invalid"], "__invalid__")
    cm = pd.crosstab(df["gold_norm"], pred, rownames=["gold"], colnames=["pred"], dropna=False)
    for label in labels:
        if label not in cm.index:
            cm.loc[label] = 0
        if label not in cm.columns:
            cm[label] = 0
    return cm.loc[list(labels), list(labels)]


def get_errors(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return incorrect examples for inspection."""

    if columns is None:
        columns = [
            "model_name",
            "task_type",
            "question",
            "gold_answer",
            "pred_answer",
            "raw_model_text",
            "answer_choices",
            "metadata",
        ]
    existing = [c for c in columns if c in df.columns]
    return df.loc[~df["correct"], existing].copy().reset_index(drop=True)


def bootstrap_metric_ci(
    df: pd.DataFrame,
    metric_name: str = "accuracy",
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> Dict[str, float]:
    """Bootstrap confidence interval for a scalar metric column from compute_metric_row."""

    rng = np.random.default_rng(seed)
    n = len(df)
    if n == 0:
        return {f"{metric_name}_mean": np.nan, f"{metric_name}_lo": np.nan, f"{metric_name}_hi": np.nan}

    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = df.iloc[idx]
        row = compute_metric_row(sub)
        if metric_name in row:
            vals.append(row[metric_name])

    if not vals:
        raise ValueError(f"Metric {metric_name!r} not found in computed metrics.")

    alpha = (1.0 - ci) / 2.0
    return {
        f"{metric_name}_mean": float(np.mean(vals)),
        f"{metric_name}_lo": float(np.quantile(vals, alpha)),
        f"{metric_name}_hi": float(np.quantile(vals, 1.0 - alpha)),
    }


def run_evaluation(
    responses_path: str | Path,
    group_cols: Sequence[str] = ("task_type",),
    metric_names: Optional[Sequence[str]] = None,
    labels: Sequence[str] = ("yes", "no", "idk", "__invalid__"),
) -> Dict[str, Any]:
    """Load a response JSONL and compute common evaluation outputs.

    Returns a dictionary containing:
        - df: prepared row-level DataFrame
        - overall: one-row DataFrame of overall metrics
        - by_group: metrics grouped by group_cols
        - confusion: confusion matrix
        - errors: incorrect examples
    """

    df = load_results(responses_path)
    return {
        "df": df,
        "overall": evaluate_overall(df, metric_names=metric_names),
        "by_group": evaluate_by_group(df, group_cols=group_cols, metric_names=metric_names),
        "confusion": confusion_matrix_df(df, labels=labels),
        "errors": get_errors(df),
    }


# Backward-compatible helper similar to the user's original function.
def score_predictions(responses_path: str | Path):
    results = run_evaluation(responses_path)
    return results["overall"], results["by_group"], results["errors"]
