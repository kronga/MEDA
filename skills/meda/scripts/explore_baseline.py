"""
Explorer baseline tool.

A fixed, callable tool that performs standard time-series characterization on
a CSV file. It is run as-is by the Explorer agent — it has no
"configure this block" section and is never edited per problem.

Output (in --out-dir):
    explore_output.json   structured results

Usage:
    uv run python explore_baseline.py \\
        --data    <path-to-data.csv> \\
        --setup   <session>/setup.yaml \\
        --out-dir <session>/eda

All paths may be absolute or relative to the current working directory.
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")


# --- Argument parsing ---

def parse_args():
    p = argparse.ArgumentParser(description="Explorer baseline tool.")
    p.add_argument("--data", required=True, help="Path to the time-series CSV file.")
    p.add_argument("--setup", required=True, help="Path to the session's setup.yaml.")
    p.add_argument(
        "--out-dir",
        required=True,
        help="Directory to write explore_output.json into.",
    )
    p.add_argument(
        "--use-sindy",
        action="store_true",
        default=None,
        help="Run SINDy derivative screening (overrides setup.yaml:use_sindy).",
    )
    return p.parse_args()


# --- Main ---

def main():
    args = parse_args()

    data_file = os.path.abspath(args.data)
    setup_path = os.path.abspath(args.setup)
    out_dir = os.path.abspath(args.out_dir)

    if not os.path.exists(data_file):
        print(f"ERROR: data file not found: {data_file}", file=sys.stderr)
        return 2
    if not os.path.exists(setup_path):
        print(f"ERROR: setup file not found: {setup_path}", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)

    with open(setup_path) as f:
        setup = yaml.safe_load(f)

    time_col = setup["time_column"]
    var_names = [v["name"] for v in setup["variables"]]
    max_deg = setup.get("poly_max_degree", 2)
    tuning_block = setup.get("tuning") or {}
    outlier_sigma = float(tuning_block.get("outlier_std_threshold", 5.0))

    # Resolve SINDy on/off: CLI flag takes precedence, then setup.yaml, default off.
    if args.use_sindy is None:
        use_sindy = bool(setup.get("use_sindy", False))
    else:
        use_sindy = bool(args.use_sindy)

    if not os.path.exists(data_file):
        print(f"ERROR: data file not found: {data_file}", file=sys.stderr)
        return 2

    df = pd.read_csv(data_file, sep=None, engine="python")
    if time_col not in df.columns:
        print(
            f"ERROR: time_column {time_col!r} (from setup.yaml) not found in "
            f"data_file columns: {list(df.columns)}",
            file=sys.stderr,
        )
        return 2
    t = df[time_col].values
    n_points = len(t)
    # Only explore variables that are actually present in the CSV; latent variables
    # defined in setup.yaml but absent from data are silently skipped here.
    var_names = [v for v in var_names if v in df.columns]
    data = {v: df[v].values for v in var_names}

    output = {}

    # 1. Time axis
    dt = np.diff(t)
    output["time_axis"] = {
        "n_points": int(n_points),
        "range": [float(t[0]), float(t[-1])],
        "step_size": float(np.median(dt)),
        "regular": bool(np.std(dt) < 0.01 * np.median(dt)),
    }

    # 2. Summary statistics
    stats = {}
    for v in var_names:
        x = data[v]
        stats[v] = {
            "min": float(np.nanmin(x)), "max": float(np.nanmax(x)),
            "mean": float(np.nanmean(x)), "std": float(np.nanstd(x)),
            "nan_count": int(np.sum(np.isnan(x)) + np.sum(np.isinf(x))),
        }
    output["summary_stats"] = stats

    # 3. Trajectory shapes
    shapes = {}
    for v in var_names:
        x = data[v]
        dx = np.diff(x)
        sign_changes = int(np.sum(np.diff(np.sign(dx)) != 0))
        is_monotone_inc = bool(np.all(dx >= 0))
        is_monotone_dec = bool(np.all(dx <= 0))

        period = None
        if sign_changes > 4:
            x_detrend = x - np.linspace(x[0], x[-1], len(x))
            fft_vals = np.abs(np.fft.rfft(x_detrend))
            freqs = np.fft.rfftfreq(len(x), d=output["time_axis"]["step_size"])
            if len(freqs) > 1:
                fft_vals[0] = 0  # ignore DC
                peak_idx = int(np.argmax(fft_vals))
                if freqs[peak_idx] > 0:
                    period = float(1.0 / freqs[peak_idx])

        n20 = max(1, len(x) // 5)
        var_first = float(np.var(x[:n20]))
        var_last = float(np.var(x[-n20:]))
        converging = (var_last < 0.1 * var_first) if var_first > 0 else False
        steady_state = float(np.mean(x[-n20:])) if converging else None

        if is_monotone_inc:
            shape_type = "monotone_increasing"
        elif is_monotone_dec:
            shape_type = "monotone_decreasing"
        elif sign_changes > 4 and period:
            shape_type = "oscillating"
        elif converging:
            shape_type = "converging"
        else:
            shape_type = "mixed"

        entry = {"type": shape_type, "sign_changes": sign_changes}
        if period:
            entry["period"] = round(period, 2)
        if steady_state is not None:
            entry["steady_state"] = round(steady_state, 4)
        shapes[v] = entry
    output["trajectory_shapes"] = shapes

    # 4. Pairwise correlations
    corr = {}
    for i, v1 in enumerate(var_names):
        for v2 in var_names[i + 1:]:
            corr[f"{v1}_{v2}"] = round(float(np.corrcoef(data[v1], data[v2])[0, 1]), 4)
    output["correlations"] = corr

    # 5. Outlier flags (sigma threshold tunable via setup.yaml:tuning)
    outliers = {}
    for v in var_names:
        x = data[v]
        dx_abs = np.abs(np.diff(x))
        threshold = outlier_sigma * np.std(dx_abs)
        count = int(np.sum(dx_abs > threshold)) if threshold > 0 else 0
        if count > 0:
            outliers[v] = count
    output["outlier_count"] = int(sum(outliers.values()))
    output["outlier_details"] = outliers

    # 6. Initial conditions
    output["initial_conditions"] = {v: round(float(data[v][0]), 6) for v in var_names}

    # 7. Derivative scales
    deriv_scales = {}
    for v in var_names:
        x = data[v]
        dxdt = (x[2:] - x[:-2]) / (t[2:] - t[:-2])
        deriv_scales[v] = {
            "min": round(float(np.min(dxdt)), 6),
            "max": round(float(np.max(dxdt)), 6),
            "mean_abs": round(float(np.mean(np.abs(dxdt))), 6),
        }
    output["derivative_scales"] = deriv_scales

    # 8. Data-derived couplings and decay rates
    couplings = {}
    decay_rates = {}
    for v1 in var_names:
        x1 = data[v1]
        dx1 = (x1[2:] - x1[:-2]) / (t[2:] - t[:-2])
        x1_mid = x1[1:-1]

        if shapes[v1]["type"] == "monotone_decreasing":
            mask = np.abs(x1_mid) > 0.01 * stats[v1]["max"]
            if int(np.sum(mask)) > 5:
                k = -dx1[mask] / x1_mid[mask]
                decay_rates[v1] = round(float(np.median(np.abs(k))), 6)

        for v2 in var_names:
            if v1 == v2:
                continue
            x2_mid = data[v2][1:-1]
            mask = (np.abs(x1_mid) > 0.01 * stats[v1]["max"]) & \
                   (np.abs(x2_mid) > 0.01 * stats[v2]["max"])
            if int(np.sum(mask)) > 5:
                product = x1_mid[mask] * x2_mid[mask]
                coupling = -dx1[mask] / product
                couplings[f"{v1}_{v2}"] = round(float(np.median(np.abs(coupling))), 8)
    output["data_derived_couplings"] = couplings

    # Normalized couplings: standardized regression coefficient (beta).
    # raw_coeff * std(term_product) / std(d_target/dt).
    # Removes scale-imbalance artifacts that inflate or suppress raw values.
    normalized_couplings = {}
    for v1 in var_names:
        x1 = data[v1]
        dx1 = (x1[2:] - x1[:-2]) / (t[2:] - t[:-2])
        x1_mid = x1[1:-1]
        std_dx1 = float(np.std(dx1))
        if std_dx1 < 1e-12:
            continue
        for v2 in var_names:
            if v1 == v2:
                continue
            key = f"{v1}_{v2}"
            if key not in couplings:
                continue
            x2_mid = data[v2][1:-1]
            mask = (np.abs(x1_mid) > 0.01 * stats[v1]["max"]) & \
                   (np.abs(x2_mid) > 0.01 * stats[v2]["max"])
            if int(np.sum(mask)) <= 5:
                continue
            product = x1_mid[mask] * x2_mid[mask]
            std_product = float(np.std(product))
            if std_product < 1e-12:
                continue
            normalized_couplings[key] = round(
                couplings[key] * std_product / std_dx1, 8
            )
    output["data_derived_couplings_normalized"] = normalized_couplings
    output["data_derived_decay_rates"] = decay_rates

    # 9. Convergence timescales
    timescales = {}
    for v in var_names:
        x = data[v]
        total_change = abs(x[-1] - x[0])
        if total_change > 0.5 * (stats[v]["max"] - stats[v]["min"]):
            target = x[0] + 0.63 * (x[-1] - x[0])
            crossings = np.where(np.diff(np.sign(x - target)) != 0)[0]
            if len(crossings) > 0:
                timescales[v] = round(float(t[crossings[0]]) - float(t[0]), 4)
    output["convergence_timescales"] = timescales

    # 10. Sum-conservation check (sum of all variables)
    var_sum = sum(data[v] for v in var_names)
    sum_min, sum_max, sum_mean = float(np.min(var_sum)), float(np.max(var_sum)), float(np.mean(var_sum))
    conserved = ((sum_max - sum_min) / sum_mean < 0.05) if sum_mean != 0 else False
    output["conservation"] = {
        "sum_min": round(sum_min, 4), "sum_max": round(sum_max, 4),
        "sum_mean": round(sum_mean, 4), "conserved": bool(conserved),
    }

    # 11. Notable patterns. A short prose summary the Explorer agent can use as
    # a starting point when writing data_exploration.md.
    notes = []
    osc_vars = [v for v, s in shapes.items() if s["type"] == "oscillating"]
    conv_vars = [v for v, s in shapes.items() if s["type"] == "converging"]
    mono_dec = [v for v, s in shapes.items() if s["type"] == "monotone_decreasing"]
    if osc_vars:
        periods = [shapes[v].get("period", "?") for v in osc_vars]
        notes.append(f"Oscillating variables: {osc_vars}, periods: {periods}")
    if conv_vars:
        notes.append(f"Converging variables: {conv_vars}")
    if mono_dec:
        notes.append(f"Monotone decreasing: {mono_dec}")
    if conserved:
        notes.append(f"Sum approximately conserved (range {sum_min:.2f}-{sum_max:.2f})")
    strong_corr = {k: v for k, v in corr.items() if abs(v) > 0.7}
    if strong_corr:
        notes.append(f"Strong correlations: {strong_corr}")
    output["notable_patterns"] = "; ".join(notes) if notes else "No strong patterns detected."

    # 12. SINDy derivative screening (optional)
    if use_sindy:
        try:
            from sindy_screen import run_sindy
            tuning_block = setup.get("tuning") or {}
            sindy_window = int(tuning_block.get("sindy_smoothing_window", 7))
            sindy_cons_tol = float(tuning_block.get("sindy_conservation_tolerance", 0.02))
            sindy_result = run_sindy(
                data_file=data_file,
                time_col=time_col,
                var_names=var_names,
                max_degree=max_deg,
                smoothing_window=sindy_window,
                conservation_tolerance=sindy_cons_tol,
            )
            output["sindy"] = sindy_result
            print(f"SINDy confidence: {sindy_result['confidence']} "
                  f"(median R²: {sindy_result['median_r2']})")
        except ImportError:
            output["sindy"] = {"error": "sindy_screen module not available"}
        except Exception as e:
            output["sindy"] = {"error": str(e)}

    # Write output
    output_path = os.path.join(out_dir, "explore_output.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Wrote: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())