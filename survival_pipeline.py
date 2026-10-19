"""Reproducible feature selection, fusion and survival evaluation utilities.

The input table must contain one row per patient, a duration column and a
binary event column. MRI, WSI and clinical columns are supplied separately.
All selection is fitted on the training split only by the caller.
"""

from pathlib import Path

import argparse
import json

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def four_stage_feature_selection(
    frame, duration, event, feature_columns, univariate_p=0.05,
    correlation_threshold=0.8, max_features=32, lasso_folds=10,
):
    """Apply the manuscript's univariate, correlation, LASSO and final steps."""
    candidates = [c for c in feature_columns if c in frame and frame[c].notna().all()]
    if not candidates:
        raise ValueError("No complete feature columns were supplied")

    p_values = {}
    c_indices = {}
    for column in candidates:
        fit = CoxPHFitter()
        fit.fit(frame[[duration, event, column]], duration_col=duration, event_col=event)
        p_values[column] = float(fit.summary.loc[column, "p"])
        c_indices[column] = float(fit.concordance_index_)
    selected = [c for c in candidates if p_values[c] < univariate_p]
    if not selected:
        raise ValueError("No features passed the univariate Cox P < 0.05 threshold")

    corr = frame[selected].corr().abs()
    keep = []
    for column in selected:
        if all(
            corr.loc[column, prior] < correlation_threshold
            or c_indices[column] >= c_indices[prior]
            for prior in keep
        ):
            keep = [prior for prior in keep
                    if corr.loc[column, prior] < correlation_threshold
                    or c_indices[prior] >= c_indices[column]]
            keep.append(column)

    if len(frame) < lasso_folds:
        raise ValueError("Training set must contain at least lasso_folds patients")
    lambdas = np.logspace(-4, 1, 20)
    fold_scores = {}
    folds = np.array_split(np.random.default_rng(42).permutation(len(frame)), lasso_folds)
    for penalty in lambdas:
        scores = []
        for fold in folds:
            validation = frame.iloc[fold]
            training = frame.drop(frame.index[fold])
            fit = CoxPHFitter(penalizer=penalty, l1_ratio=1.0)
            fit.fit(training[[duration, event] + keep],
                    duration_col=duration, event_col=event)
            scores.append(fit.score(validation[[duration, event] + keep],
                                    scoring_method="log_likelihood"))
        fold_scores[str(penalty)] = float(np.mean(scores))
    best_penalty = float(max(fold_scores, key=fold_scores.get))
    penalized = CoxPHFitter(penalizer=best_penalty, l1_ratio=1.0)
    penalized.fit(frame[[duration, event] + keep], duration_col=duration, event_col=event)
    coefficients = penalized.params_.abs().sort_values(ascending=False)
    nonzero = list(coefficients[coefficients > 1e-8].head(max_features).index)
    return nonzero, {
        "univariate": selected, "correlation_pruned": keep,
        "lasso_penalty": best_penalty, "lasso_cv_scores": fold_scores,
        "lasso_coefficients": coefficients.to_dict(),
    }


def late_fusion(frame, modality_columns, clinical_columns, duration, event):
    """Fit one Cox model to modality risk scores and clinical variables."""
    missing = [c for c in modality_columns + clinical_columns + [duration, event]
               if c not in frame]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    model = CoxPHFitter()
    model.fit(frame[modality_columns + clinical_columns + [duration, event]],
              duration_col=duration, event_col=event)
    return model, model.predict_partial_hazard(frame).to_numpy().ravel()


def time_dependent_auc(frame, risk, duration, event, horizons):
    """Calculate fixed-horizon AUC with complete-case censoring eligibility."""
    result = {}
    times = frame[duration].to_numpy()
    events = frame[event].to_numpy().astype(bool)
    for horizon in horizons:
        observed = (events & (times <= horizon)) | (times > horizon)
        labels = events & (times <= horizon)
        if np.unique(labels[observed]).size < 2:
            result[str(horizon)] = None
        else:
            result[str(horizon)] = float(roc_auc_score(labels[observed], risk[observed]))
    return result


def km_summary(frame, risk, duration, event):
    """Report median-risk Kaplan-Meier separation and log-rank P value."""
    high = risk >= np.median(risk)
    test = logrank_test(
        frame.loc[high, duration], frame.loc[~high, duration],
        event_observed_A=frame.loc[high, event],
        event_observed_B=frame.loc[~high, event],
    )
    return {"threshold": float(np.median(risk)), "logrank_p": float(test.p_value)}


def decision_curve(frame, risk_probability, duration, event, horizon, thresholds=None):
    """Return net benefit from calibrated event probabilities at a horizon."""
    thresholds = np.linspace(0.05, 0.95, 19) if thresholds is None else thresholds
    times = frame[duration].to_numpy()
    labels = (frame[event].to_numpy().astype(bool) & (times <= horizon)).astype(int)
    rows = []
    for threshold in thresholds:
        predicted = risk_probability >= threshold
        tp = np.sum(predicted & (labels == 1))
        fp = np.sum(predicted & (labels == 0))
        n = len(labels)
        rows.append({"threshold": float(threshold),
                     "net_benefit": float(tp / n - fp / n * threshold / (1 - threshold))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate late-fusion Cox model.")
    parser.add_argument("--table", required=True)
    parser.add_argument("--duration", default="time")
    parser.add_argument("--event", default="event")
    parser.add_argument("--modality-columns", nargs="+", required=True)
    parser.add_argument("--clinical-columns", nargs="*", default=[])
    parser.add_argument("--horizons", type=float, nargs="+", default=[12, 24, 36])
    parser.add_argument("--split-column",
                        help="Optional column with train, internal_validation, external_test labels")
    parser.add_argument("--output", default="survival_results")
    args = parser.parse_args()

    frame = pd.read_csv(args.table)
    feature_columns = args.modality_columns + args.clinical_columns
    if args.split_column:
        train = frame[frame[args.split_column] == "train"].copy()
        evaluation_sets = {
            label: frame[frame[args.split_column] == label].copy()
            for label in ("internal_validation", "external_test")
        }
        evaluation_sets = {k: v for k, v in evaluation_sets.items() if not v.empty}
    else:
        train, test = train_test_split(frame, test_size=0.3, random_state=42,
                                        stratify=frame[args.event])
        evaluation_sets = {"internal_validation": test}
    columns, stages = four_stage_feature_selection(
        train, args.duration, args.event, feature_columns
    )
    scaler = StandardScaler().fit(train[columns])
    train_scaled = train.copy()
    train_scaled[columns] = scaler.transform(train[columns])
    model, _ = late_fusion(train_scaled, columns, [], args.duration, args.event)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    output.joinpath("selection.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")
    for label, evaluation in evaluation_sets.items():
        evaluation = evaluation.copy()
        evaluation[columns] = scaler.transform(evaluation[columns])
        risk = model.predict_partial_hazard(evaluation).to_numpy().ravel()
        baseline = float(model.baseline_survival_.iloc[
            (model.baseline_survival_.index.to_numpy() <= args.horizons[0]).sum() - 1, 0
        ]) if np.any(model.baseline_survival_.index <= args.horizons[0]) else 1.0
        risk_probability = 1 - np.power(baseline, risk)
        pd.DataFrame({"patient_index": evaluation.index, "risk": risk}).to_csv(
            output / f"{label}_risk_scores.csv", index=False
        )
        metrics = time_dependent_auc(evaluation, risk, args.duration, args.event,
                                      args.horizons)
        metrics["c_index"] = float(concordance_index(
            evaluation[args.duration], -risk, evaluation[args.event]))
        metrics["km"] = km_summary(evaluation, risk, args.duration, args.event)
        output.joinpath(f"{label}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        decision_curve(evaluation, risk_probability, args.duration, args.event,
                       args.horizons[0]).to_csv(
            output / f"{label}_decision_curve.csv", index=False
        )


if __name__ == "__main__":
    main()
