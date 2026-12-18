#!/usr/bin/env python3
"""Postprocess one-step HiOpBBpy BO experiments saved as run.json files.

Research questions:
  (1) How does initial GP accuracy/calibration change with training size/kernel?
  (2) Are better GP fits associated with better one-step BO decisions?
  (3) Do BnB vs. multistart differences depend on GP quality?

Read-only with respect to the input sweep. Standard-library + NumPy are required;
Matplotlib is needed only with --plots. See README_postprocess_hiopbbpy.md.
"""

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


GP_METRICS = (
    "rmse", "mae", "r2", "rms_z", "coverage_95", "calibration_error",
    "promising_rmse", "promising_coverage_95", "mean_sigma",
)
KEY_FIELDS = ("problem", "gp_kernel", "nsamples", "beta", "seed", "boiter")
GP_KEY_FIELDS = ("problem", "gp_kernel", "nsamples", "seed")
GP_GROUP = ("problem", "gp_kernel", "nsamples")
BO_GROUP = ("problem", "gp_kernel", "nsamples", "beta", "mode")
PAIR_GROUP = ("problem", "gp_kernel", "nsamples", "beta")


def as_number(value):
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                return None
            return as_number(value[0])
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def as_int(value):
    number = as_number(value)
    return int(number) if number is not None and number.is_integer() else None


def get_in(mapping, *keys, default=None):
    obj = mapping
    for key in keys:
        if not isinstance(obj, dict):
            return default
        obj = obj.get(key)
    return obj if obj is not None else default


def first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def as_json_text(value):
    if value is None:
        return ""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def same_numeric(a, b, *, rtol=1e-9, atol=1e-11):
    """Return True/False, or None if one or both numeric arrays are absent."""
    if a is None or b is None:
        return None
    try:
        xa = np.asarray(a, dtype=float)
        xb = np.asarray(b, dtype=float)
        return bool(xa.shape == xb.shape and
                    np.allclose(xa, xb, rtol=rtol, atol=atol, equal_nan=False))
    except (TypeError, ValueError):
        return False


def issue(issues, kind, path, detail):
    issues.append({"kind": kind, "file": str(path), "detail": detail})


def initial_metrics(record):
    for item in record.get("gp_checkpoints", []) or []:
        if item.get("stage") == "initial":
            return item.get("metrics", {}) or {}
    return {}


def first_selected_details(record):
    history = record.get("bo_history", {}) or {}
    details = history.get("selected_point_diagnostics", []) or []
    return details[0] if details else {}


def first_history_y(record):
    values = get_in(record, "bo_history", "y_history", default=[])
    if not values:
        return None
    row = values[0]
    return as_number(row[0] if isinstance(row, (list, tuple)) and row else row)


def first_history_x(record):
    values = get_in(record, "bo_history", "x_history", default=[])
    if not values:
        return None
    return values[0]


def load_run(path, issues):
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        if not isinstance(record, dict):
            raise ValueError("run.json must contain an object")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        issue(issues, "invalid_json", path, f"{type(exc).__name__}: {exc}")
        return None

    config = record.get("config", {}) or {}
    summary = record.get("summary", {}) or {}
    selected = first_selected_details(record)
    solver = record.get("acquisition_solver_diagnostics", {}) or {}
    hyper = record.get("gp_initial_hyperparameters", {}) or {}
    metrics = initial_metrics(record)
    initial_check = next((item for item in record.get("gp_checkpoints", []) or []
                          if item.get("stage") == "initial"), {})
    checkpoint_hyper = initial_check.get("hyperparameters", {}) or {}
    actual_theta = hyper.get("optimal_theta")
    actual_sigma = hyper.get("sigma2")
    check_theta = same_numeric(actual_theta, checkpoint_hyper.get("optimal_theta"))
    check_sigma = same_numeric(actual_sigma, checkpoint_hyper.get("sigma2"))
    if False in (check_theta, check_sigma):
        check_gp_matches = False
        issue(issues, "gp_diagnostic_refit_mismatch", path,
              "Initial GP quality metrics were computed from a refitted GP whose "
              "hyperparameters differ from the model used by BO")
    elif None in (check_theta, check_sigma):
        check_gp_matches = None
    else:
        check_gp_matches = True
    problem_obj = record.get("problem", {}) or {}

    mode = summary.get("mode")
    if not mode:
        if isinstance(config.get("bnb"), bool):
            mode = "bnb" if config["bnb"] else "multistart"
        else:
            mode = solver.get("mode")
    if mode in ("no-bnb", "local", "slsqp"):
        mode = "multistart"
    elif mode == "BnB":
        mode = "bnb"

    initial_y = first_not_none(
        as_number(summary.get("initial_best_objective")),
        _initial_min_y(record),
    )
    selected_y = first_not_none(as_number(selected.get("y")), first_history_y(record))
    final_y = first_not_none(as_number(summary.get("final_best_objective")),
                             min(initial_y, selected_y) if initial_y is not None and selected_y is not None else None)
    gain = max(0.0, initial_y - final_y) if initial_y is not None and final_y is not None else None
    if gain is not None and final_y > initial_y + 1e-8:
        issue(issues, "inconsistent_objective", path,
              "Final best objective exceeds initial best objective")
    if selected_y is not None and final_y is not None and initial_y is not None:
        expected = min(selected_y, initial_y)
        if as_int(config.get("boiter")) == 1 and not math.isclose(final_y, expected, rel_tol=1e-7, abs_tol=1e-8):
            issue(issues, "inconsistent_objective", path,
                  "One-step final best objective is inconsistent with initial best and selected y")

    acq_value = first_not_none(
        as_number(selected.get("lcb_value")),
        as_number(summary.get("selected_lcb_value")),
        as_number(get_in(record, "bo_history", "pre_update_selected_acqf_values", default=[{}])[0].get(
            "pre_update_selected_acqf_value")
        ) if get_in(record, "bo_history", "pre_update_selected_acqf_values", default=[]) else None,
    )
    gp_mean = first_not_none(as_number(selected.get("gp_mean")),
                             as_number(summary.get("selected_gp_mean")))
    gp_std = first_not_none(as_number(selected.get("gp_std")),
                            as_number(summary.get("selected_gp_std")))
    selected_x = first_not_none(selected.get("x"), first_history_x(record))
    beta = as_number(first_not_none(config.get("beta"), summary.get("beta")))

    # Store a local diagnostic for source-code/API conventions: the script's
    # LCBacquisition.evaluate value should be the authoritative value.
    computed_acq = (gp_mean - beta * gp_std if None not in (gp_mean, beta, gp_std) else None)
    formula_diff = (acq_value - computed_acq if None not in (acq_value, computed_acq) else None)
    if formula_diff is not None and abs(formula_diff) > 1e-7 * max(1, abs(acq_value)):
        issue(issues, "lcb_formula_mismatch", path,
              f"LCBacquisition value differs from mu - beta*sigma by {formula_diff:.6g}; "
              "retaining the actual acquisition value")

    row = {
        "file": str(path),
        "run_name": record.get("run_name", path.parent.name),
        "status": record.get("status", summary.get("status", "unknown")),
        "problem": first_not_none(config.get("problem"), problem_obj.get("name") if isinstance(problem_obj, dict) else None, summary.get("problem")),
        "nx": first_not_none(as_int(problem_obj.get("nx") if isinstance(problem_obj, dict) else None), as_int(summary.get("nx")), as_int(config.get("nx"))),
        "gp_kernel": config.get("gp_kernel"),
        "nsamples": as_int(config.get("nsamples")),
        "beta": beta,
        "seed": as_int(config.get("seed")),
        "boiter": as_int(config.get("boiter")),
        "nretraingp": as_int(config.get("nretraingp")),
        "bnbmaxiter": as_int(config.get("bnbmaxiter")),
        "mode": mode,
        "initial_best": initial_y,
        "selected_y": selected_y,
        "final_best": final_y,
        "improvement": gain,
        "improved": int(gain > 1e-12) if gain is not None else None,
        "selected_x": as_json_text(selected_x),
        "selected_gp_mean": gp_mean,
        "selected_gp_std": gp_std,
        "selected_lcb_value": acq_value,
        "lcb_formula_difference": formula_diff,
        "selected_gp_source": selected.get("source"),
        "gp_initial_optimal_theta": as_json_text(hyper.get("optimal_theta")),
        "gp_initial_sigma2": as_number(hyper.get("sigma2")),
        "gp_initial_trend_beta": as_json_text(hyper.get("trend_beta")),
        "gp_metrics_hyperparams_match_initial": check_gp_matches,
        "n_test": as_int(metrics.get("n_test")),
        "bo_elapsed_seconds": first_not_none(as_number(solver.get("bo_optimize_elapsed_seconds")),
                                             as_number(summary.get("bo_optimize_elapsed_seconds"))),
        "acq_elapsed_seconds": first_not_none(as_number(solver.get("acquisition_solver_elapsed_seconds")),
                                              as_number(summary.get("acquisition_solver_elapsed_seconds"))),
        "bnb_total_branches": first_not_none(as_number(solver.get("bnb_total_branches")),
                                             as_number(summary.get("bnb_total_branches"))),
        "bnb_lb": as_number(solver.get("bnb_final_lower_bound")),
        "bnb_ub": as_number(solver.get("bnb_final_upper_bound")),
        "bnb_gap": as_number(solver.get("bnb_final_abs_gap")),
        "error_type": get_in(record, "error", "type"),
        "error_message": get_in(record, "error", "message"),
        "_initial_x": get_in(record, "initial_data", "x_train"),
        "_initial_y": get_in(record, "initial_data", "y_train"),
        "_theta": hyper.get("optimal_theta"),
        "_sigma2": hyper.get("sigma2"),
        "_trend": hyper.get("trend_beta"),
    }
    for metric in GP_METRICS:
        row["gp_" + metric] = first_not_none(
            as_number(metrics.get(metric)),
            as_number(summary.get("gp_initial_" + metric)),
        )
    row["gp_abs_rms_z_minus_1"] = (
        abs(row["gp_rms_z"] - 1) if row["gp_rms_z"] is not None else None)
    row["gp_abs_coverage_95_minus_0p95"] = (
        abs(row["gp_coverage_95"] - 0.95) if row["gp_coverage_95"] is not None else None)

    if row["status"] == "success" and (row["improvement"] is None or row["selected_lcb_value"] is None):
        issue(issues, "missing_diagnostic", path,
              "Successful run is missing one-step improvement or selected LCB value")
    if row["boiter"] not in (None, 1):
        issue(issues, "multistep_run", path,
              "This analysis uses first-iteration data only; results from multistep runs are excluded from paired summaries")
    return row


def _initial_min_y(record):
    values = get_in(record, "initial_data", "y_train")
    if values is None:
        return None
    try:
        return float(np.min(np.asarray(values, dtype=float)))
    except (ValueError, TypeError):
        return None


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fieldnames})


def public_fields(rows):
    fields = []
    for row in rows:
        for key in row:
            if not key.startswith("_") and key not in fields:
                fields.append(key)
    return fields


def key_for(row, fields):
    return tuple(row.get(field) for field in fields)


def key_as_dict(key, fields):
    return dict(zip(fields, key))


def ordered_group_keys(groups):
    return sorted(groups, key=lambda item: tuple(str(x) for x in item))


def stats(data, prefix):
    vals = [float(v) for v in data if as_number(v) is not None]
    return {
        f"{prefix}_n": len(vals),
        f"{prefix}_mean": statistics.mean(vals) if vals else None,
        f"{prefix}_median": statistics.median(vals) if vals else None,
        f"{prefix}_sd": statistics.stdev(vals) if len(vals) > 1 else None,
        f"{prefix}_sem": statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else None,
    }


def group_summaries(rows, group_fields, metric_fields, *, rates=()):
    groups = defaultdict(list)
    for row in rows:
        groups[key_for(row, group_fields)].append(row)
    result = []
    for key in ordered_group_keys(groups):
        members = groups[key]
        item = {**key_as_dict(key, group_fields), "n": len(members)}
        for name in metric_fields:
            item.update(stats((m.get(name) for m in members), name))
        for name in rates:
            values = [int(m[name]) for m in members if m.get(name) is not None]
            item[name + "_n"] = len(values)
            item[name + "_rate"] = statistics.mean(values) if values else None
        result.append(item)
    return result


def identical_gp(a, b):
    """True / False / None for matched inputs and initial fitted hyperparameters."""
    matches = (
        same_numeric(a.get("_initial_x"), b.get("_initial_x")),
        same_numeric(a.get("_initial_y"), b.get("_initial_y")),
        same_numeric(a.get("_theta"), b.get("_theta")),
        same_numeric(a.get("_sigma2"), b.get("_sigma2")),
    )
    if False in matches:
        return False, "initial data / theta / sigma2 do not agree"
    if None in matches:
        return None, "cannot verify all initial data, theta, and sigma2"
    return True, ""


def expected_keys():
    """Current sweep: 1,440 pairs (2 problems x 4 kernels x 3 sizes x 2 betas x 30 seeds)."""
    return [
        (problem, kernel, nsamples, beta, seed, 1)
        for problem, kernel, nsamples, beta, seed in itertools.product(
            ("Hartmann", "Branin"),
            ("se", "matern12", "matern32", "matern52"),
            (20, 40, 80), (2.0, 3.0), range(30)
        )
    ]


def choose_unique(rows, issues, label):
    """Use one successful run; exclude ambiguous repeated successful runs."""
    successful = [r for r in rows if r["status"] == "success"]
    if len(rows) > 1:
        issue(issues, "repeated_configuration", "", f"{label}: {len(rows)} records ({len(successful)} successful)")
    if len(successful) > 1:
        return None, "duplicate_success"
    if not successful:
        return None, "failed" if rows else "missing"
    return successful[0], "success"


def make_pairs(runs, issues, require_grid):
    by_key = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["mode"] not in ("bnb", "multistart"):
            issue(issues, "unknown_mode", r["file"], f"Unknown mode {r['mode']!r}")
            continue
        if any(r.get(field) is None for field in KEY_FIELDS):
            issue(issues, "missing_pairing_key", r["file"], "Missing problem, kernel, size, beta, seed or boiter")
            continue
        by_key[key_for(r, KEY_FIELDS)][r["mode"]].append(r)
    keys = set(by_key)
    if require_grid:
        keys.update(expected_keys())

    pairs = []
    for key in ordered_group_keys({k: None for k in keys}):
        members = by_key.get(key, {})
        bnb, bnb_state = choose_unique(members.get("bnb", []), issues, f"{key}: bnb")
        local, local_state = choose_unique(members.get("multistart", []), issues, f"{key}: multistart")
        row = {**key_as_dict(key, KEY_FIELDS),
               "bnb_state": bnb_state, "multistart_state": local_state,
               "bnb_file": bnb["file"] if bnb else "",
               "multistart_file": local["file"] if local else "",
               "pair_status": "", "pair_reason": ""}
        if bnb_state != "success" or local_state != "success":
            row["pair_status"] = "incomplete"
            row["pair_reason"] = f"bnb={bnb_state}; multistart={local_state}"
        elif row["boiter"] != 1:
            row["pair_status"] = "excluded_multistep"
            row["pair_reason"] = "Only one-step comparisons supported"
        else:
            match, detail = identical_gp(bnb, local)
            row["initial_gp_matched"] = match
            if match is not True:
                row["pair_status"] = "gp_mismatch" if match is False else "unverified_gp"
                row["pair_reason"] = detail
                issue(issues, row["pair_status"], bnb["file"], f"Compared with {local['file']}: {detail}")
            elif any(r.get(field) is None for r in (bnb, local)
                     for field in ("selected_lcb_value", "improvement", "selected_y")):
                row["pair_status"] = "missing_comparison_value"
                row["pair_reason"] = "Selected acquisition value, selected objective or improvement missing"
            else:
                row["pair_status"] = "ok"
                row["initial_gp_matched"] = True
                # Positive deltas favor BnB (lower acquisition / better objective).
                row["delta_acq_local_minus_bnb"] = local["selected_lcb_value"] - bnb["selected_lcb_value"]
                row["delta_selected_y_local_minus_bnb"] = local["selected_y"] - bnb["selected_y"]
                row["delta_improvement_bnb_minus_local"] = bnb["improvement"] - local["improvement"]
                row["bnb_improvement"] = bnb["improvement"]
                row["multistart_improvement"] = local["improvement"]
                row["bnb_selected_y"] = bnb["selected_y"]
                row["multistart_selected_y"] = local["selected_y"]
                row["bnb_selected_lcb"] = bnb["selected_lcb_value"]
                row["multistart_selected_lcb"] = local["selected_lcb_value"]
                row["bnb_selected_gp_std"] = bnb["selected_gp_std"]
                row["multistart_selected_gp_std"] = local["selected_gp_std"]
                row["initial_best"] = bnb["initial_best"]
                row["bnb_better_acq"] = int(row["delta_acq_local_minus_bnb"] > 1e-8)
                row["local_better_acq"] = int(row["delta_acq_local_minus_bnb"] < -1e-8)
                row["bnb_better_improvement"] = int(row["delta_improvement_bnb_minus_local"] > 1e-8)
                row["local_better_improvement"] = int(row["delta_improvement_bnb_minus_local"] < -1e-8)
                row["bnb_better_selected_y"] = int(row["delta_selected_y_local_minus_bnb"] > 1e-8)
                row["local_better_selected_y"] = int(row["delta_selected_y_local_minus_bnb"] < -1e-8)
                # Deliberately keep acquisition and objective judgments separate.
                # The 'local helps despite worse acquisition' cases are a
                # hypothesis-relevant observation, not proof of GP miscalibration.
                row["local_lower_y_despite_bnb_lower_lcb"] = int(
                    row["bnb_better_acq"] and row["local_better_selected_y"])
                row["local_better_bo_despite_bnb_lower_lcb"] = int(
                    row["bnb_better_acq"] and row["local_better_improvement"])
                row["bnb_better_bo_with_bnb_lower_lcb"] = int(
                    row["bnb_better_acq"] and row["bnb_better_improvement"])
                row["acquisition_winner"] = (
                    "bnb" if row["bnb_better_acq"] else
                    "multistart" if row["local_better_acq"] else "tie")
                row["bo_winner"] = (
                    "bnb" if row["bnb_better_improvement"] else
                    "multistart" if row["local_better_improvement"] else "tie")
                row["selected_y_winner"] = (
                    "bnb" if row["bnb_better_selected_y"] else
                    "multistart" if row["local_better_selected_y"] else "tie")
                row["bnb_improved"] = bnb["improved"]
                row["multistart_improved"] = local["improved"]
                row["both_improved"] = int(bnb["improved"] and local["improved"])
                row["neither_improved"] = int(not bnb["improved"] and not local["improved"])
                # Use one value per *paired* initial GP (not two optimizer records).
                for met in GP_METRICS:
                    row["gp_" + met] = bnb.get("gp_" + met)
                row["gp_abs_rms_z_minus_1"] = bnb.get("gp_abs_rms_z_minus_1")
                row["gp_abs_coverage_95_minus_0p95"] = bnb.get("gp_abs_coverage_95_minus_0p95")
                row["gp_n_test"] = bnb.get("n_test")
                row["gp_metrics_hyperparams_match_initial"] = bnb.get("gp_metrics_hyperparams_match_initial")
                row["bnb_elapsed_seconds"] = bnb.get("bo_elapsed_seconds")
                row["multistart_elapsed_seconds"] = local.get("bo_elapsed_seconds")
                if (bnb.get("gp_rmse") is not None and local.get("gp_rmse") is not None and
                    not math.isclose(bnb["gp_rmse"], local["gp_rmse"], rel_tol=1e-7, abs_tol=1e-9)):
                    issue(issues, "diagnostic_refit_variation", bnb["file"],
                          "GP initial RMSE differs between paired runs despite matching initial data/parameters")
        pairs.append(row)
    return pairs


def make_unique_gp_fits(runs, issues):
    groups = defaultdict(list)
    for run in runs:
        if (run["status"] == "success" and run["boiter"] == 1 and
            all(run.get(field) is not None for field in GP_KEY_FIELDS)):
            groups[key_for(run, GP_KEY_FIELDS)].append(run)
    result = []
    for key in ordered_group_keys(groups):
        members = groups[key]
        reference = members[0]
        consistency = all(identical_gp(reference, row)[0] is True for row in members[1:])
        if not consistency:
            issue(issues, "gp_fit_group_mismatch", reference["file"],
                  f"GP initial fit differs among modes/betas for GP key={key}")
        gp_row = {**key_as_dict(key, GP_KEY_FIELDS),
                  "n_repeated_runs": len(members),
                  "consistent_across_modes_betas": int(consistency),
                  "representative_file": reference["file"],
                  "n_test": reference.get("n_test"),
                  "gp_metrics_hyperparams_match_initial": reference.get("gp_metrics_hyperparams_match_initial"),
                  "gp_initial_optimal_theta": reference.get("gp_initial_optimal_theta"),
                  "gp_initial_sigma2": reference.get("gp_initial_sigma2")}
        for metric in GP_METRICS:
            gp_row["gp_" + metric] = reference.get("gp_" + metric)
        gp_row["gp_abs_rms_z_minus_1"] = reference.get("gp_abs_rms_z_minus_1")
        gp_row["gp_abs_coverage_95_minus_0p95"] = reference.get("gp_abs_coverage_95_minus_0p95")
        result.append(gp_row)
    return result


def attach_gp_quality_strata(pairs, gp_fits):
    """Descriptive tertiles of measured GP quality within each problem+kernel.

    Strata determined from unique initial GP fits so that repeats over beta or
    optimizer do not change the cutoffs. 'Better' is strictly relative; not a
    claim that the GP is calibrated or truly accurate.
    """
    group = defaultdict(list)
    for g in gp_fits:
        if g["consistent_across_modes_betas"] and g["gp_metrics_hyperparams_match_initial"] is not False:
            group[(g["problem"], g["gp_kernel"])].append(g)

    cutoffs = {}
    for key, members in group.items():
        for metric in ("gp_rmse", "gp_abs_rms_z_minus_1"):
            vals = [row[metric] for row in members if row.get(metric) is not None]
            if len(vals) >= 3:
                cutoffs[(key, metric)] = np.quantile(vals, [1 / 3, 2 / 3])

    gp_lookup = {key_for(g, GP_KEY_FIELDS): g for g in gp_fits}
    for pair in pairs:
        if pair.get("pair_status") != "ok":
            continue
        gp = gp_lookup.get(key_for(pair, GP_KEY_FIELDS))
        if not gp or not gp["consistent_across_modes_betas"] or gp["gp_metrics_hyperparams_match_initial"] is False:
            continue
        key = (gp["problem"], gp["gp_kernel"])
        for metric, out in (("gp_rmse", "rmse_tertile"),
                            ("gp_abs_rms_z_minus_1", "rmsz_calibration_tertile")):
            val = gp.get(metric)
            bounds = cutoffs.get((key, metric))
            if val is None or bounds is None:
                continue
            pair[out] = ("better" if val <= bounds[0] else
                         "middle" if val <= bounds[1] else "worse")


def save_plots(out_dir, gp_fits, runs, pairs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"WARNING: --plots requested but Matplotlib is unavailable: {exc}", file=sys.stderr)
        return 0

    plotdir = out_dir / "figures"
    plotdir.mkdir(parents=True, exist_ok=True)
    created = 0
    valid_gp = [g for g in gp_fits if g["consistent_across_modes_betas"]
                and g["gp_metrics_hyperparams_match_initial"] is not False]
    problems = sorted({g["problem"] for g in valid_gp})
    metrics = [
        ("gp_rmse", "GP RMSE", None),
        ("gp_r2", "GP $R^2$", None),
        ("gp_rms_z", "RMS standardized residual", 1.0),
        ("gp_coverage_95", "Empirical 95% interval coverage", 0.95),
    ]
    for problem in problems:
        for metric, ylabel, target in metrics:
            fig, ax = plt.subplots(figsize=(7.4, 4.3))
            plotted = False
            for kernel in sorted({g["gp_kernel"] for g in valid_gp if g["problem"] == problem}):
                series = []
                for size in sorted({g["nsamples"] for g in valid_gp if g["problem"] == problem and g["gp_kernel"] == kernel}):
                    values = [g[metric] for g in valid_gp if g["problem"] == problem and
                              g["gp_kernel"] == kernel and g["nsamples"] == size and g[metric] is not None]
                    if values:
                        mean = statistics.mean(values)
                        sem = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0
                        series.append((size, mean, sem))
                if series:
                    ax.errorbar([v[0] for v in series], [v[1] for v in series],
                                yerr=[v[2] for v in series], marker="o", capsize=3, label=kernel)
                    plotted = True
            if target is not None:
                ax.axhline(target, ls="--", lw=1.2, color="gray", label="reference")
            ax.set_xlabel("Number of initial samples")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{problem}: GP quality versus initial training size")
            ax.grid(alpha=0.2)
            if plotted:
                ax.legend()
            fig.tight_layout()
            fig.savefig(plotdir / f"{problem}_gp_{metric}.png", dpi=180)
            plt.close(fig)
            created += 1

        valid_runs = [r for r in runs if r["problem"] == problem and r["status"] == "success"
                      and r["boiter"] == 1 and r.get("gp_rmse") is not None
                      and r.get("improvement") is not None
                      and r.get("gp_metrics_hyperparams_match_initial") is not False]
        if valid_runs:
            fig, ax = plt.subplots(figsize=(7.4, 4.3))
            for mode, marker in (("bnb", "o"), ("multistart", "x")):
                rs = [r for r in valid_runs if r["mode"] == mode]
                ax.scatter([r["gp_rmse"] for r in rs], [r["improvement"] for r in rs],
                           alpha=0.55, marker=marker, label=mode, s=25)
            ax.set_xlabel("Initial GP RMSE")
            ax.set_ylabel("One-step improvement in best objective")
            ax.set_title(f"{problem}: GP accuracy vs BO improvement (descriptive)")
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(plotdir / f"{problem}_gp_rmse_vs_bo_improvement.png", dpi=180)
            plt.close(fig)
            created += 1

        valid_pairs = [p for p in pairs if p["problem"] == problem and p["pair_status"] == "ok"
                       and p.get("gp_rmse") is not None
                       and p.get("gp_metrics_hyperparams_match_initial") is not False]
        if valid_pairs:
            for ykey, ylabel, filename in (
                ("delta_improvement_bnb_minus_local", "BnB - multistart: one-step improvement", "gp_rmse_vs_bnb_bo_advantage"),
                ("delta_acq_local_minus_bnb", "Multistart - BnB: selected LCB", "gp_rmse_vs_bnb_lcb_advantage"),
            ):
                fig, ax = plt.subplots(figsize=(7.4, 4.3))
                for kernel in sorted({p["gp_kernel"] for p in valid_pairs}):
                    rs = [p for p in valid_pairs if p["gp_kernel"] == kernel]
                    ax.scatter([r["gp_rmse"] for r in rs], [r[ykey] for r in rs],
                               alpha=0.65, label=kernel, s=25)
                ax.axhline(0, lw=1, ls="--", color="gray")
                ax.set_xlabel("Initial GP RMSE")
                ax.set_ylabel(ylabel)
                ax.set_title(f"{problem}: BnB advantage vs GP accuracy")
                ax.legend()
                ax.grid(alpha=0.2)
                fig.tight_layout()
                fig.savefig(plotdir / f"{problem}_{filename}.png", dpi=180)
                plt.close(fig)
                created += 1

            fig, ax = plt.subplots(figsize=(7.4, 4.3))
            for kernel in sorted({p["gp_kernel"] for p in valid_pairs}):
                rs = [p for p in valid_pairs if p["gp_kernel"] == kernel]
                ax.scatter([r["delta_acq_local_minus_bnb"] for r in rs],
                           [r["delta_improvement_bnb_minus_local"] for r in rs],
                           alpha=0.65, label=kernel, s=25)
            ax.axhline(0, lw=1, ls="--", color="gray")
            ax.axvline(0, lw=1, ls="--", color="gray")
            ax.set_xlabel("LCB advantage: multistart - BnB (positive favors BnB)")
            ax.set_ylabel("BO improvement: BnB - multistart")
            ax.set_title(f"{problem}: acquisition vs objective advantage")
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(plotdir / f"{problem}_lcb_advantage_vs_bo_advantage.png", dpi=180)
            plt.close(fig)
            created += 1

            # Focused view of the criticism: a lower LCB with BnB can still
            # lead to a worse actual selected point than multistart.
            discordant = [p for p in valid_pairs if p["bnb_better_acq"]]
            if discordant:
                fig, ax = plt.subplots(figsize=(7.4, 4.3))
                for bo_winner, marker in (("bnb", "o"), ("multistart", "x"), ("tie", "s")):
                    vals = [p for p in discordant if p["bo_winner"] == bo_winner]
                    if vals:
                        ax.scatter([p["gp_rmse"] for p in vals],
                                   [p["delta_improvement_bnb_minus_local"] for p in vals],
                                   marker=marker, label=f"BO winner: {bo_winner}", s=26, alpha=0.65)
                ax.axhline(0, lw=1, ls="--", color="gray")
                ax.set_xlabel("Initial GP RMSE")
                ax.set_ylabel("BO improvement: BnB - multistart")
                ax.set_title(f"{problem}: outcomes where BnB found lower LCB")
                ax.legend()
                ax.grid(alpha=0.2)
                fig.tight_layout()
                fig.savefig(plotdir / f"{problem}_better_bnb_lcb_vs_bo_by_gp_rmse.png", dpi=180)
                plt.close(fig)
                created += 1
    return created


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-root", type=Path, default=Path("runs/sweep_v1"),
                        help="Recursively search for run.json files")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/sweep_v1"),
                        help="Directory for postprocessing CSVs and optional figures")
    parser.add_argument("--expect-current-sweep", action="store_true",
                        help="Report all missing cases in the planned 2x4x3x2x30 grid (1440 pairs)")
    parser.add_argument("--plots", action="store_true",
                        help="Also produce PNG figures (requires matplotlib)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    paths = sorted(args.input_root.rglob("run.json")) if args.input_root.is_dir() else []
    if not paths:
        print(f"ERROR: No run.json files found under {args.input_root}", file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    issues = []
    runs = []
    for path in paths:
        row = load_run(path, issues)
        if row is not None:
            runs.append(row)
    if not runs:
        print("ERROR: No readable run.json files", file=sys.stderr)
        return 2

    pairs = make_pairs(runs, issues, args.expect_current_sweep)
    gp_fits = make_unique_gp_fits(runs, issues)
    attach_gp_quality_strata(pairs, gp_fits)

    # Group summaries deliberately use independent GP fits for stage 1,
    # successful individual runs for stage 2, and only verified pairs for stage 3.
    gp_quality = group_summaries(
        [g for g in gp_fits if g["consistent_across_modes_betas"]
         and g["gp_metrics_hyperparams_match_initial"] is not False],
        GP_GROUP, ["gp_" + m for m in GP_METRICS],
    )
    bo = group_summaries(
        [r for r in runs if r["status"] == "success" and r["boiter"] == 1],
        BO_GROUP, ["improvement", "selected_y", "bo_elapsed_seconds"], rates=("improved",),
    )
    ok_pairs = [p for p in pairs if p["pair_status"] == "ok"]
    pair_summ = group_summaries(
        ok_pairs, PAIR_GROUP,
        ["delta_acq_local_minus_bnb", "delta_improvement_bnb_minus_local",
         "delta_selected_y_local_minus_bnb", "bnb_improvement", "multistart_improvement"],
        rates=("bnb_better_acq", "local_better_acq", "bnb_better_improvement",
               "local_better_improvement", "bnb_better_selected_y", "local_better_selected_y",
               "local_lower_y_despite_bnb_lower_lcb",
               "local_better_bo_despite_bnb_lower_lcb",
               "bnb_better_bo_with_bnb_lower_lcb",
               "bnb_improved", "multistart_improved", "both_improved", "neither_improved"),
    )
    quality_rows = []
    for dimension, label in (("rmse_tertile", "RMSE within problem + kernel"),
                             ("rmsz_calibration_tertile", "abs(RMS z - 1) within problem + kernel")):
        selected = [p for p in ok_pairs if p.get(dimension)]
        for row in group_summaries(
            selected, ("problem", "gp_kernel", "beta", dimension),
            ["delta_acq_local_minus_bnb", "delta_improvement_bnb_minus_local"],
            rates=("bnb_better_acq", "bnb_better_improvement", "local_better_improvement",
                   "local_lower_y_despite_bnb_lower_lcb",
                   "local_better_bo_despite_bnb_lower_lcb"),
        ):
            row["quality_measure"] = label
            row["quality_stratum"] = row.pop(dimension)
            quality_rows.append(row)

    # A contingency table directly tests the concern that multistart can make
    # a more useful objective evaluation despite a worse acquisition value.
    # Values count matched experiments and are grouped by problem/kernel/size/beta.
    contingency = group_summaries(
        ok_pairs, PAIR_GROUP + ("acquisition_winner", "bo_winner"),
        ["delta_acq_local_minus_bnb", "delta_improvement_bnb_minus_local"],
    )
    # Also summarize this disagreement within data-defined GP quality groups.
    discordance_strata = []
    for dimension, label in (("rmse_tertile", "RMSE"),
                             ("rmsz_calibration_tertile", "abs(RMS z - 1)")):
        selected = [p for p in ok_pairs if p.get(dimension)]
        for item in group_summaries(
            selected, ("problem", "gp_kernel", "beta", dimension),
            ["delta_acq_local_minus_bnb", "delta_improvement_bnb_minus_local"],
            rates=("local_lower_y_despite_bnb_lower_lcb",
                   "local_better_bo_despite_bnb_lower_lcb",
                   "bnb_better_acq", "bnb_better_improvement", "local_better_improvement"),
        ):
            item["quality_measure"] = label
            item["quality_stratum"] = item.pop(dimension)
            discordance_strata.append(item)

    for filename, rows in (
        ("runs.csv", runs),
        ("gp_fits.csv", gp_fits),
        ("pairs.csv", pairs),
        ("gp_quality_summary.csv", gp_quality),
        ("bo_outcome_summary.csv", bo),
        ("pair_summary.csv", pair_summ),
        ("acquisition_vs_bo_contingency.csv", contingency),
        ("quality_strata_summary.csv", quality_rows),
        ("discordance_by_gp_quality.csv", discordance_strata),
        ("issues.csv", issues),
    ):
        fields = public_fields(rows)
        if not fields and filename == "issues.csv":
            fields = ["kind", "file", "detail"]
        write_csv(args.output_dir / filename, rows, fields)

    nfig = save_plots(args.output_dir, gp_fits, runs, pairs) if args.plots else 0
    statuses = defaultdict(int)
    for r in runs:
        statuses[r["status"]] += 1
    pair_statuses = defaultdict(int)
    for pair in pairs:
        pair_statuses[pair["pair_status"]] += 1
    print(f"Read {len(runs)} run records from {len(paths)} JSON files")
    print("Run status:", ", ".join(f"{k}={v}" for k, v in sorted(statuses.items())))
    print(f"Unique initial GPs: {len(gp_fits)}")
    print("Pair status:", ", ".join(f"{k}={v}" for k, v in sorted(pair_statuses.items())))
    print(f"Issues recorded: {len(issues)}")
    print(f"CSV output: {args.output_dir}")
    if args.plots:
        print(f"Figures created: {nfig} in {args.output_dir / 'figures'}")
    if not args.expect_current_sweep:
        print("Note: Unstarted configurations are not enumerated; use --expect-current-sweep to report missing jobs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
