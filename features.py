import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis


FEATURE_GROUPS = {
    "Statistical": [
        "mean_kwh", "std_kwh", "median_kwh", "iqr_kwh", "min_kwh",
        "max_kwh", "range_kwh", "cv_kwh", "skew_kwh", "kurt_kwh"
    ],
    "Intermittency": [
        "zero_days_count", "zero_days_ratio", "max_consec_zeros",
        "low_usage_days_ratio", "active_days_ratio", "zero_to_nonzero_transitions"
    ],
    "Temporal_Shift": [
        "first_half_mean", "second_half_mean", "half_ratio", "half_diff",
        "linear_slope", "last_7d_mean", "last_7d_to_overall_ratio", "max_drop_1d"
    ],
    "Volatility": [
        "mean_abs_diff", "max_spike_1d", "lag1_autocorr", "lag7_autocorr",
        "rolling_3d_std_mean", "energy_entropy"
    ],
    "Quantile_Tail": [
        "q10_kwh", "q90_kwh", "q90_to_q50_ratio", "q10_to_q50_ratio"
    ],
}


def _parse_tsf_file(file_path: str, n_days: int = 26):
    """Parses Monash/London .tsf files and aggregates sub-daily series into daily kWh."""
    series_ids = []
    rows = []
    in_data = False

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("@"):
                if line.lower().startswith("@data"):
                    in_data = True
                continue
            if not in_data:
                continue

            parts = line.split(":")
            s_id = parts[0].strip()
            raw_vals = parts[-1].split(",")
            vals = np.array(
                [np.nan if v.strip() in ("?", "", "NaN", "nan") else float(v) for v in raw_vals],
                dtype=float,
            )
            vals = np.nan_to_num(vals, nan=0.0)

            # London smart meters are typically half-hourly (48 intervals/day)
            if len(vals) >= n_days * 48:
                trimmed = vals[: n_days * 48].reshape(n_days, 48).sum(axis=1)
            elif len(vals) >= n_days:
                trimmed = vals[:n_days]
            else:
                trimmed = np.pad(vals, (0, n_days - len(vals)), mode="constant")

            series_ids.append(s_id)
            rows.append(trimmed)

    cols = [f"day_{i+1:02d}" for i in range(n_days)]
    daily_df = pd.DataFrame(rows, columns=cols)
    return pd.Series(series_ids, name="CONS_NO"), daily_df, None


def load_consumption_matrix(file_path: str, n_days: int = 26):
    """Loads either SGCC CSV or London TSF consumption data into a clean daily matrix."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {os.path.abspath(file_path)}")

    if file_path.lower().endswith(".tsf"):
        return _parse_tsf_file(file_path, n_days=n_days)

    df = pd.read_csv(file_path)
    meta_cols = [c for c in ["CONS_NO", "FLAG"] if c in df.columns]
    date_cols = [c for c in df.columns if c not in meta_cols]

    # Sort date columns chronologically when parseable
    try:
        sorted_dates = sorted(date_cols, key=lambda x: pd.to_datetime(x))
        date_cols = sorted_dates
    except Exception:
        pass

    selected_cols = date_cols[:n_days]
    daily_df = df[selected_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if daily_df.shape[1] < n_days:
        for i in range(daily_df.shape[1], n_days):
            daily_df[f"pad_day_{i+1}"] = 0.0

    ids = df["CONS_NO"].astype(str) if "CONS_NO" in df.columns else pd.Series(
        [f"METER_{i:05d}" for i in range(len(df))], name="CONS_NO"
    )
    y = df["FLAG"].astype(int).values if "FLAG" in df.columns else None
    return ids, daily_df, y


def _max_consecutive_zeros(arr: np.ndarray) -> int:
    max_run = 0
    curr = 0
    for v in arr:
        if v <= 1e-6:
            curr += 1
            if curr > max_run:
                max_run = curr
        else:
            curr = 0
    return max_run


def extract_behavioral_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Extracts 34 leak-free, row-wise multi-scale behavioral features per consumer."""
    mat = np.maximum(daily_df.values.astype(float), 0.0)
    n_samples, n_days = mat.shape
    eps = 1e-6
    half = max(n_days // 2, 1)
    t = np.arange(n_days, dtype=float)
    t_centered = t - t.mean()
    t_denom = np.sum(t_centered ** 2) + eps

    records = []
    for i in range(n_samples):
        x = mat[i]
        mean_v = float(np.mean(x))
        std_v = float(np.std(x))
        med_v = float(np.median(x))
        q10, q25, q75, q90 = np.percentile(x, [10, 25, 75, 90])
        iqr_v = float(q75 - q25)
        min_v = float(np.min(x))
        max_v = float(np.max(x))
        range_v = max_v - min_v
        cv_v = std_v / (mean_v + eps)
        skew_v = float(skew(x)) if std_v > eps else 0.0
        kurt_v = float(kurtosis(x)) if std_v > eps else 0.0

        # Intermittency
        is_zero = (x <= eps).astype(int)
        zero_cnt = int(np.sum(is_zero))
        zero_ratio = zero_cnt / n_days
        max_c_zero = _max_consecutive_zeros(x)
        low_ratio = float(np.mean(x < 0.2 * (mean_v + eps)))
        active_ratio = 1.0 - zero_ratio
        transitions = int(np.sum(np.abs(np.diff(is_zero))))

        # Temporal Shift
        first_mean = float(np.mean(x[:half]))
        second_mean = float(np.mean(x[half:]))
        half_ratio = second_mean / (first_mean + eps)
        half_diff = second_mean - first_mean
        slope = float(np.sum(t_centered * (x - mean_v)) / t_denom)
        last7_mean = float(np.mean(x[-min(7, n_days):]))
        last7_ratio = last7_mean / (mean_v + eps)
        diffs = np.diff(x)
        max_drop = float(np.min(diffs)) if len(diffs) > 0 else 0.0

        # Volatility & Autocorrelation
        mean_abs_diff = float(np.mean(np.abs(diffs))) if len(diffs) > 0 else 0.0
        max_spike = float(np.max(diffs)) if len(diffs) > 0 else 0.0
        if std_v > eps and n_days > 2:
            lag1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
            lag1 = 0.0 if np.isnan(lag1) else lag1
        else:
            lag1 = 0.0
        if std_v > eps and n_days > 8:
            lag7 = float(np.corrcoef(x[:-7], x[7:])[0, 1])
            lag7 = 0.0 if np.isnan(lag7) else lag7
        else:
            lag7 = 0.0

        if n_days >= 3:
            roll_stds = [np.std(x[j:j + 3]) for j in range(n_days - 2)]
            roll3_std_mean = float(np.mean(roll_stds))
        else:
            roll3_std_mean = std_v

        p = x / (np.sum(x) + eps)
        p_pos = p[p > 0]
        entropy = float(-np.sum(p_pos * np.log2(p_pos + eps)))

        # Quantile Ratios
        q90_q50 = float(q90 / (med_v + eps))
        q10_q50 = float(q10 / (med_v + eps))

        records.append({
            "mean_kwh": mean_v,
            "std_kwh": std_v,
            "median_kwh": med_v,
            "iqr_kwh": iqr_v,
            "min_kwh": min_v,
            "max_kwh": max_v,
            "range_kwh": range_v,
            "cv_kwh": cv_v,
            "skew_kwh": skew_v,
            "kurt_kwh": kurt_v,
            "zero_days_count": zero_cnt,
            "zero_days_ratio": zero_ratio,
            "max_consec_zeros": max_c_zero,
            "low_usage_days_ratio": low_ratio,
            "active_days_ratio": active_ratio,
            "zero_to_nonzero_transitions": transitions,
            "first_half_mean": first_mean,
            "second_half_mean": second_mean,
            "half_ratio": half_ratio,
            "half_diff": half_diff,
            "linear_slope": slope,
            "last_7d_mean": last7_mean,
            "last_7d_to_overall_ratio": last7_ratio,
            "max_drop_1d": max_drop,
            "mean_abs_diff": mean_abs_diff,
            "max_spike_1d": max_spike,
            "lag1_autocorr": lag1,
            "lag7_autocorr": lag7,
            "rolling_3d_std_mean": roll3_std_mean,
            "energy_entropy": entropy,
            "q10_kwh": float(q10),
            "q90_kwh": float(q90),
            "q90_to_q50_ratio": q90_q50,
            "q10_to_q50_ratio": q10_q50,
        })

    return pd.DataFrame(records)