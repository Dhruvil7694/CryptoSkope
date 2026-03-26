# python_service/model/evaluate.py
import numpy as np
import pandas as pd


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of predictions where predicted direction matches actual direction."""
    correct = np.sign(y_true) == np.sign(y_pred)
    return float(correct.mean())


def walk_forward_backtest(
    df: pd.DataFrame,
    horizon: str,
    n_rounds: int = 4,
    n_estimators: int = 200,
) -> dict:
    """
    Walk-forward validation: expand training window, test on next block.
    Returns averaged metrics across all rounds.
    """
    from model.train import build_training_dataset, train_quantile_models, FEATURE_COLS

    n = len(df)
    fold_size = n // (n_rounds + 1)
    mae_scores, dir_scores, coverage_scores = [], [], []

    for i in range(n_rounds):
        train_end = fold_size * (i + 1)
        test_end = min(train_end + fold_size, n)
        train_df = df.iloc[:train_end]
        test_df = df.iloc[train_end:test_end]
        if len(train_df) < 50 or len(test_df) < 10:
            continue
        X_train, y_train_dict = build_training_dataset(train_df, horizon)
        models = train_quantile_models(X_train, y_train_dict[horizon], n_estimators)
        X_test, y_test_dict = build_training_dataset(test_df, horizon)
        y_true = y_test_dict[horizon].values
        p50_pred = models["p50"].predict(X_test)
        p10_pred = models["p10"].predict(X_test)
        p90_pred = models["p90"].predict(X_test)
        mae_scores.append(np.mean(np.abs(y_true - p50_pred)))
        dir_scores.append(directional_accuracy(y_true, p50_pred))
        in_range = np.mean((y_true >= p10_pred) & (y_true <= p90_pred))
        coverage_scores.append(in_range)

    return {
        "mae": float(np.mean(mae_scores)) if mae_scores else float("nan"),
        "directional_accuracy": float(np.mean(dir_scores)) if dir_scores else 0.5,
        "quantile_coverage_80pct": float(np.mean(coverage_scores)) if coverage_scores else float("nan"),
        "n_rounds": len(mae_scores),
    }
