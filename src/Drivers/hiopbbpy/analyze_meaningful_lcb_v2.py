#!/usr/bin/env python3
"""Analyze one-step HiOpBBpy paired acquisition and sampling decisions.

Input: pairs.csv produced by postprocess_hiopbbpy.py.
Optional: gp_fits.csv for GP-quality quantiles based on all available fits,
including fits without successful paired BO runs.

Only verified, one-step, paired runs enter conditional comparisons. The script
never treats a finite-budget BnB result as a certified global optimum.

Requires Python 3.9+ and NumPy; Matplotlib is optional (--plots).
"""

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


GP_FIELDS = {
  "rmse": "gp_rmse",
  "rmsz_error": "gp_rms_z",
  "coverage_error": "gp_coverage_95",
}
QUALITY_SCOPES = ("within_problem", "within_problem_kernel")
QUALITY_BINS = ("better", "middle", "worse")


def as_float(value):
  try:
    if value is None or value == "":
      return None
    val = float(value)
    return val if math.isfinite(val) else None
  except (TypeError, ValueError):
    return None


def read_csv(path):
  with Path(path).open(newline="", encoding="utf-8") as stream:
    return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  rows = list(rows)
  if fields is None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
  with path.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)


def choice(difference, tolerance):
  if difference > tolerance:
    return "bnb"
  if difference < -tolerance:
    return "multistart"
  return "tie"


def quality_score(row, metric):
  if metric == "rmse":
    return as_float(row.get("gp_rmse"))
  if metric == "rmsz_error":
    value = as_float(row.get("gp_rms_z"))
    return abs(value - 1.0) if value is not None else None
  if metric == "coverage_error":
    value = as_float(row.get("gp_coverage_95"))
    return abs(value - 0.95) if value is not None else None
  raise ValueError(metric)


def fit_key(row):
  return (row.get("problem"), row.get("gp_kernel"),
          row.get("nsamples"), row.get("seed"))


def scope_key(row, scope):
  if scope == "within_problem":
    return (row.get("problem"),)
  return (row.get("problem"), row.get("gp_kernel"))


def make_quality_cutoffs(fits):
  """Use unique GP fits, not multiple betas/modes, to determine terciles."""
  pools = defaultdict(list)
  unique = {}
  for row in fits:
    if str(row.get("gp_metrics_hyperparams_match_initial", "True")).lower() in ("false", "0"):
      continue
    unique.setdefault(fit_key(row), row)
  for row in unique.values():
    for scope in QUALITY_SCOPES:
      for metric in GP_FIELDS:
        score = quality_score(row, metric)
        if score is not None:
          pools[(scope, scope_key(row, scope), metric)].append(score)
  cutoffs = {}
  for key, values in pools.items():
    q1, q2 = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
    cutoffs[key] = (float(q1), float(q2), len(values))
  return cutoffs, len(unique)


def annotate_quality(row, cutoffs):
  for scope in QUALITY_SCOPES:
    for metric in GP_FIELDS:
      label = ""
      score = quality_score(row, metric)
      bounds = cutoffs.get((scope, scope_key(row, scope), metric))
      if score is not None and bounds is not None:
        low, high, _ = bounds
        if score <= low:
          label = "better"
        elif score >= high:
          label = "worse"
        else:
          label = "middle"
      row[f"{scope}_{metric}_stratum"] = label


def classify_pair(row, acq_rel_tol, acq_abs_tol, obj_rel_tol, obj_abs_tol):
  """Return annotated row; data-quality checks are separate from tolerances."""
  out = dict(row)
  out["analysis_status"] = ""
  out["analysis_reason"] = ""

  if row.get("pair_status") != "ok":
    out["analysis_status"] = "excluded"
    out["analysis_reason"] = "pair_status=" + str(row.get("pair_status"))
    return out
  if str(row.get("initial_gp_matched", "")).lower() not in ("true", "1"):
    out["analysis_status"] = "excluded"
    out["analysis_reason"] = "initial_GP_not_verified"
    return out
  if str(row.get("boiter")) != "1":
    out["analysis_status"] = "excluded"
    out["analysis_reason"] = "not_one_step_BO"
    return out

  needed = ("bnb_selected_lcb", "multistart_selected_lcb",
            "bnb_selected_y", "multistart_selected_y", "initial_best")
  vals = {key: as_float(row.get(key)) for key in needed}
  if any(val is None for val in vals.values()):
    out["analysis_status"] = "excluded"
    out["analysis_reason"] = "missing_or_nonfinite_selected_values"
    return out

  bnb_a = vals["bnb_selected_lcb"]
  local_a = vals["multistart_selected_lcb"]
  bnb_y = vals["bnb_selected_y"]
  local_y = vals["multistart_selected_y"]
  initial = vals["initial_best"]

  acq_scale = max(1.0, abs(bnb_a), abs(local_a))
  abs_gap = local_a - bnb_a
  acq_threshold = max(acq_abs_tol, acq_rel_tol * acq_scale)
  winner = choice(abs_gap, acq_threshold)
  obj_scale = max(1.0, abs(initial), abs(bnb_y), abs(local_y))
  obj_threshold = max(obj_abs_tol, obj_rel_tol * obj_scale)
  bnb_gain = max(0.0, initial - bnb_y)
  local_gain = max(0.0, initial - local_y)
  gain_diff = bnb_gain - local_gain
  selected_y_diff = local_y - bnb_y
  out.update({
    "analysis_status": "meaningful" if winner != "tie" else "near_tie",
    "analysis_reason": "",
    "acq_scale": acq_scale,
    "acq_abs_threshold": acq_threshold,
    "normalized_acq_advantage": abs_gap / acq_scale,
    "acq_advantage": abs_gap,
    "acq_winner_meaningful": winner,
    "objective_scale": obj_scale,
    "objective_abs_threshold": obj_threshold,
    "bnb_gain_recomputed": bnb_gain,
    "multistart_gain_recomputed": local_gain,
    "bo_advantage": gain_diff,
    "bo_winner_meaningful": choice(gain_diff, obj_threshold),
    "selected_y_advantage": selected_y_diff,
    "selected_y_winner_meaningful": choice(selected_y_diff, obj_threshold),
    "multistart_better_selected_y_despite_bnb_better_lcb": int(
      winner == "bnb" and selected_y_diff < -obj_threshold),
    "multistart_better_bo_despite_bnb_better_lcb": int(
      winner == "bnb" and gain_diff < -obj_threshold),
    "bnb_better_bo_with_bnb_better_lcb": int(
      winner == "bnb" and gain_diff > obj_threshold),
  })
  return out


def add_numeric_summary(row, data):
  n = len(data)
  row["n"] = n
  if n == 0:
    return row
  for col, output_prefix in (("bo_advantage", "bo_advantage"),
                             ("selected_y_advantage", "selected_y_advantage"),
                             ("normalized_acq_advantage", "normalized_acq_advantage")):
    values = [as_float(rec.get(col)) for rec in data]
    values = [v for v in values if v is not None]
    row[output_prefix + "_mean"] = statistics.mean(values) if values else ""
    row[output_prefix + "_median"] = statistics.median(values) if values else ""
  for prefix, col in (("bo", "bo_winner_meaningful"),
                      ("selected_y", "selected_y_winner_meaningful")):
    counts = Counter(rec.get(col) for rec in data)
    for label in ("bnb", "multistart", "tie"):
      row[f"{prefix}_{label}_n"] = counts[label]
      row[f"{prefix}_{label}_rate"] = counts[label] / n
  row["multistart_better_bo_despite_bnb_lcb_n"] = sum(
    int(rec["multistart_better_bo_despite_bnb_better_lcb"]) for rec in data)
  row["multistart_better_selected_y_despite_bnb_lcb_n"] = sum(
    int(rec["multistart_better_selected_y_despite_bnb_better_lcb"]) for rec in data)
  return row


def summarize_by_groups(rows, dimensions):
  out = []
  for group_label, fields in dimensions:
    grouped = defaultdict(list)
    for rec in rows:
      grouped[tuple(rec.get(f, "") for f in fields)].append(rec)
    for key, data in sorted(grouped.items(), key=lambda p: str(p[0])):
      base = {"grouping": group_label, "acq_winner": "all_meaningful"}
      base.update(dict(zip(fields, key)))
      out.append(add_numeric_summary(base, data))
      for who in ("bnb", "multistart"):
        sub = [rec for rec in data if rec["acq_winner_meaningful"] == who]
        if sub:
          row = {**base, "acq_winner": who}
          out.append(add_numeric_summary(row, sub))
  return out


def quality_summary(meaningful):
  groups = defaultdict(list)
  for row in meaningful:
    for scope in QUALITY_SCOPES:
      for metric in GP_FIELDS:
        level = row.get(f"{scope}_{metric}_stratum", "")
        if level not in QUALITY_BINS:
          continue
        for group in ("problem", "problem_kernel"):
          kernel = row["gp_kernel"] if group == "problem_kernel" else "ALL"
          key = (group, row["problem"], kernel, row["beta"], scope,
                 metric, level, row["acq_winner_meaningful"])
          groups[key].append(row)
  out = []
  for key, data in sorted(groups.items(), key=lambda x: str(x[0])):
    names = ("grouping", "problem", "gp_kernel", "beta", "quality_scope",
             "quality_metric", "quality_stratum", "acq_winner")
    out.append(add_numeric_summary(dict(zip(names, key)), data))
  return out


def threshold_sensitivity(valid, rel_thresholds, acq_abs_tol, obj_rel_tol, obj_abs_tol):
  groups = defaultdict(list)
  for rec in valid:
    groups[("problem", rec["problem"], "ALL", rec["beta"])].append(rec)
    groups[("problem_kernel", rec["problem"], rec["gp_kernel"], rec["beta"])].append(rec)
  out = []
  for (grouping, problem, kernel, beta), data in sorted(groups.items(), key=lambda x: str(x[0])):
    for rel in rel_thresholds:
      recalculated = [classify_pair(r, rel, acq_abs_tol, obj_rel_tol, obj_abs_tol)
                      for r in data]
      meaningful = [r for r in recalculated if r["analysis_status"] == "meaningful"]
      bnb = [r for r in meaningful if r["acq_winner_meaningful"] == "bnb"]
      local = [r for r in meaningful if r["acq_winner_meaningful"] == "multistart"]
      bnb_bo = Counter(r["bo_winner_meaningful"] for r in bnb)
      local_bo = Counter(r["bo_winner_meaningful"] for r in local)
      out.append({
        "grouping": grouping, "problem": problem, "gp_kernel": kernel,
        "beta": beta, "acq_rel_tol": rel, "acq_abs_tol": acq_abs_tol,
        "valid_pairs": len(data), "meaningful_pairs": len(meaningful),
        "meaningful_rate": len(meaningful) / len(data) if data else "",
        "bnb_lower_lcb_n": len(bnb), "multistart_lower_lcb_n": len(local),
        "bnb_lower_lcb_bo_bnb_n": bnb_bo["bnb"],
        "bnb_lower_lcb_bo_multistart_n": bnb_bo["multistart"],
        "bnb_lower_lcb_bo_tie_n": bnb_bo["tie"],
        "bnb_lower_lcb_multistart_win_rate": bnb_bo["multistart"] / len(bnb) if bnb else "",
        "local_lower_lcb_bo_bnb_n": local_bo["bnb"],
        "local_lower_lcb_bo_multistart_n": local_bo["multistart"],
        "local_lower_lcb_bo_tie_n": local_bo["tie"],
      })
  return out


def figure_scatter(meaningful, output):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  for problem in sorted({r["problem"] for r in meaningful}):
    subset = [r for r in meaningful if r["problem"] == problem]
    if not subset:
      continue
    fig, ax = plt.subplots(figsize=(8, 5))
    for winner, marker in (("bnb", "o"), ("multistart", "x")):
      vals = [r for r in subset if r["acq_winner_meaningful"] == winner and
              as_float(r.get("gp_rmse")) is not None]
      if vals:
        ax.scatter([float(r["gp_rmse"]) for r in vals],
                   [float(r["bo_advantage"]) for r in vals],
                   label=f"Lower LCB: {winner} (n={len(vals)})",
                   alpha=0.8, s=35, marker=marker)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="Initial GP RMSE", ylabel="BnB - multistart: incumbent improvement",
           title=f"{problem}: one-step BO outcome for meaningful LCB gaps")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output / f"{problem}_meaningful_lcb_vs_bo.png", dpi=180)
    plt.close(fig)


def figure_outcomes_by_quality(meaningful, output):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  for problem in sorted({r["problem"] for r in meaningful}):
    pool = [r for r in meaningful if r["problem"] == problem and
            r["acq_winner_meaningful"] == "bnb"]
    if not pool:
      continue
    groups = [
      [r for r in pool if r.get("within_problem_rmse_stratum") == cat]
      for cat in QUALITY_BINS
    ]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    heights = np.zeros(3)
    for winner, label in (("bnb", "BnB better"),
                          ("multistart", "Multistart better"),
                          ("tie", "Tie")):
      values = [100 * sum(r["bo_winner_meaningful"] == winner for r in group) / len(group)
                if group else 0 for group in groups]
      ax.bar(range(3), values, bottom=heights, label=label)
      heights += np.array(values)
    for i, group in enumerate(groups):
      ax.text(i, max(heights[i], 0) + 2, f"n={len(group)}", ha="center", fontsize=10)
    ax.set_xticks(range(3), ["Lower RMSE", "Middle RMSE", "Higher RMSE"])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Share of pairs (%)")
    ax.set_title(f"{problem}: outcomes when BnB found meaningfully lower LCB")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    fig.savefig(output / f"{problem}_bnb_lower_lcb_by_rmse_tertile.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_threshold_sensitivity(rows, output):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  for problem in sorted({r["problem"] for r in rows if r["grouping"] == "problem"}):
    sub = sorted([r for r in rows if r["problem"] == problem and
                  r["grouping"] == "problem"], key=lambda r: float(r["acq_rel_tol"]))
    if not sub:
      continue
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = [100 * float(r["acq_rel_tol"]) for r in sub]
    ax.plot(x, [int(r["bnb_lower_lcb_n"]) for r in sub], "o-", label="BnB lower LCB")
    ax.plot(x, [int(r["multistart_lower_lcb_n"]) for r in sub], "s-", label="Multistart lower LCB")
    ax.set(xlabel="Relative LCB difference threshold (%)",
           ylabel="Number of qualifying pairs",
           title=f"{problem}: sensitivity to acquisition-gap threshold")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / f"{problem}_threshold_sensitivity.png", dpi=180)
    plt.close(fig)




def figure_acquisition_gap_vs_bo(meaningful, output):
  """All meaningful pairs; positive x means BnB found lower LCB."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  for problem in sorted({r["problem"] for r in meaningful}):
    sub = [r for r in meaningful if r["problem"] == problem]
    fig, ax = plt.subplots(figsize=(8, 5))
    for kernel in sorted({r["gp_kernel"] for r in sub}):
      data = [r for r in sub if r["gp_kernel"] == kernel]
      ax.scatter([100 * float(r["normalized_acq_advantage"]) for r in data],
                 [float(r["bo_advantage"]) for r in data],
                 label=f"{kernel} (n={len(data)})", alpha=0.75, s=35)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="LCB advantage: (multistart - BnB) / LCB scale (%)",
           ylabel="BnB - multistart: incumbent improvement",
           title=f"{problem}: meaningful LCB gaps versus one-step BO advantage")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output / f"{problem}_lcb_gap_vs_bo.png", dpi=180)
    plt.close(fig)


def figure_bnb_lower_selected_objective(meaningful, output):
  """Compare actual selected objectives even when regret improvement ties at 0."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  for problem in sorted({r["problem"] for r in meaningful}):
    sub = [r for r in meaningful if r["problem"] == problem and
           r["acq_winner_meaningful"] == "bnb" and
           as_float(r.get("gp_rmse")) is not None]
    if not sub:
      continue
    fig, ax = plt.subplots(figsize=(8, 5))
    for kernel in sorted({r["gp_kernel"] for r in sub}):
      data = [r for r in sub if r["gp_kernel"] == kernel]
      ax.scatter([float(r["gp_rmse"]) for r in data],
                 [float(r["selected_y_advantage"]) for r in data],
                 label=f"{kernel} (n={len(data)})", alpha=0.8, s=35)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="Initial GP RMSE",
           ylabel="f(multistart point) - f(BnB point)",
           title=f"{problem}: selected objectives when BnB found lower LCB")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output / f"{problem}_bnb_lower_lcb_selected_y_vs_rmse.png", dpi=180)
    plt.close(fig)


# --- Additional selected-location analysis (v2) -------------------------------
# The earlier acquisition-gap analysis is retained, with these additions.

STANDARD_BOUNDS = {
  # Confirmed by the observed output ranges for the supplied benchmarks.
  "Branin": [[-5.0, 10.0], [0.0, 15.0]],
  "Hartmann": [[0.0, 1.0]] * 6,
}
DECISION_CLASSES = (
  "same_location_similar_lcb",
  "same_location_meaningful_lcb_gap",
  "different_location_similar_lcb",
  "different_location_meaningful_lcb",
  "location_unavailable",
  "excluded",
)


def parse_selected_point(value):
  """Read a numeric coordinate vector from CSV-encoded JSON or a list."""
  import json
  if value is None or value == "":
    return None
  try:
    if isinstance(value, str):
      value = json.loads(value)
    point = np.asarray(value, dtype=float)
    if point.ndim == 2 and point.shape[0] == 1:
      point = point[0]
    if point.ndim != 1 or point.size == 0 or not np.all(np.isfinite(point)):
      return None
    return point
  except (ValueError, TypeError):
    return None


def run_key(row, mode):
  return (str(row.get("problem", "")), str(row.get("gp_kernel", "")),
          str(row.get("nsamples", "")), str(as_float(row.get("beta"))),
          str(row.get("seed", "")), str(row.get("boiter", "")), mode)


def index_run_rows(rows):
  by_file = defaultdict(list)
  by_config = defaultdict(list)
  for row in rows:
    if row.get("status") != "success":
      continue
    if row.get("file"):
      by_file[row["file"]].append(row)
    by_config[run_key(row, row.get("mode", ""))].append(row)
  return by_file, by_config


def find_run_row(pair, mode, by_file, by_config):
  """Prefer exact file matches; fall back only to an unambiguous config key."""
  file_ref = pair.get("bnb_file" if mode == "bnb" else "multistart_file", "")
  matches = by_file.get(file_ref, []) if file_ref else []
  if matches:
    if len(matches) != 1 or run_key(matches[0], mode) != run_key(pair, mode):
      return None, "ambiguous_or_inconsistent_file_match"
    return matches[0], "matched_by_file"
  matches = by_config.get(run_key(pair, mode), [])
  if len(matches) == 1:
    return matches[0], "matched_by_configuration"
  return None, "ambiguous_configuration" if matches else "no_matching_run"


def selected_point_from_run(pair, mode, run_row):
  """Reject a joined coordinate if saved objective or LCB conflicts."""
  pair_prefix = "bnb" if mode == "bnb" else "multistart"
  if run_row is not None:
    p = parse_selected_point(run_row.get("selected_x"))
    if p is not None:
      for run_name, pair_name in (("selected_y", f"{pair_prefix}_selected_y"),
                                  ("selected_lcb_value", f"{pair_prefix}_selected_lcb")):
        a, b = as_float(run_row.get(run_name)), as_float(pair.get(pair_name))
        if a is not None and b is not None and not math.isclose(
            a, b, rel_tol=1e-7, abs_tol=1e-8):
          return None, "joined_run_values_disagree"
      return p, "runs_csv"
  direct = parse_selected_point(pair.get(f"{pair_prefix}_selected_x"))
  if direct is not None:
    return direct, "pairs_csv"
  return None, "coordinates_not_available"


def bounds_from_json_file(reference, root, cache):
  """Optional: read exact problem.xlimits from individual run.json files."""
  import json
  if not reference:
    return None
  ref = Path(reference)
  candidates = [ref]
  if root is not None:
    candidates.append(root / ref)
    # `root` may be the sweep folder rather than the project root.
    candidates.append(root / ref.parent.name / "run.json")
  for path in candidates:
    try:
      path = path.resolve()
      if path not in cache:
        with path.open(encoding="utf-8") as stream:
          record = json.load(stream)
        cache[path] = record.get("problem", {}).get("xlimits")
      if cache[path] is not None:
        return cache[path]
    except (OSError, ValueError, TypeError, AttributeError):
      continue
  return None


def valid_bounds(value, ndim):
  try:
    arr = np.asarray(value, dtype=float)
    if arr.shape == (ndim, 2) and np.all(np.isfinite(arr)) and np.all(arr[:, 1] > arr[:, 0]):
      return arr
  except (ValueError, TypeError):
    pass
  return None


def resolve_bounds(pair, point, overrides, run_json_root, cache):
  """Prefer explicit bounds, then actual run.json xlimits, then benchmark defaults."""
  ndim = len(point)
  problem = pair.get("problem", "")
  if problem in overrides:
    bounds = valid_bounds(overrides[problem], ndim)
    return (bounds, "user_bounds_json") if bounds is not None else (None, "invalid_user_bounds")
  for reference in (pair.get("bnb_file"), pair.get("multistart_file")):
    from_file = bounds_from_json_file(reference, run_json_root, cache)
    bounds = valid_bounds(from_file, ndim)
    if bounds is not None:
      return bounds, "run_json_problem_xlimits"
  bounds = valid_bounds(STANDARD_BOUNDS.get(problem), ndim)
  if bounds is not None:
    return bounds, "standard_benchmark_bounds"
  return None, "bounds_unavailable"


def annotate_selected_location(row, by_file, by_config, loc_tol,
                               bounds_overrides, run_json_root, json_cache):
  """Add normalized distance and decision class, preserving all earlier fields."""
  out = dict(row)
  out.update({
    "bnb_selected_x_json": "", "multistart_selected_x_json": "",
    "selected_location_join": "", "selected_location_status": "",
    "bounds_source": "", "normalized_distance_rms": "",
    "normalized_distance_euclidean": "", "raw_distance_euclidean": "",
    "location_tolerance": loc_tol, "decision_class": "excluded",
    "different_points": "", "both_fail_to_improve": "",
  })
  if out.get("analysis_status") == "excluded":
    out["selected_location_status"] = "pair_excluded"
    return out

  bnb_row, bnb_match = find_run_row(out, "bnb", by_file, by_config)
  local_row, local_match = find_run_row(out, "multistart", by_file, by_config)
  bnb_x, bnb_source = selected_point_from_run(out, "bnb", bnb_row)
  local_x, local_source = selected_point_from_run(out, "multistart", local_row)
  out["selected_location_join"] = f"bnb:{bnb_match};multistart:{local_match}"
  out["selected_location_status"] = f"bnb:{bnb_source};multistart:{local_source}"
  out["both_fail_to_improve"] = int(
    float(out["bnb_gain_recomputed"]) <= 0.0 and
    float(out["multistart_gain_recomputed"]) <= 0.0)
  import json
  if bnb_x is not None:
    out["bnb_selected_x_json"] = json.dumps(bnb_x.tolist(), separators=(",", ":"))
  if local_x is not None:
    out["multistart_selected_x_json"] = json.dumps(local_x.tolist(), separators=(",", ":"))
  if bnb_x is None or local_x is None or bnb_x.shape != local_x.shape:
    out["decision_class"] = "location_unavailable"
    return out

  bounds, source = resolve_bounds(out, bnb_x, bounds_overrides, run_json_root, json_cache)
  out["bounds_source"] = source
  if bounds is None:
    out["decision_class"] = "location_unavailable"
    return out
  # Fail safely if the supplied coordinates are outside their declared domain.
  width = bounds[:, 1] - bounds[:, 0]
  eps = 1e-6 * width
  if (np.any(bnb_x < bounds[:, 0] - eps) or np.any(bnb_x > bounds[:, 1] + eps) or
      np.any(local_x < bounds[:, 0] - eps) or np.any(local_x > bounds[:, 1] + eps)):
    out["selected_location_status"] += ";coordinates_outside_bounds"
    out["decision_class"] = "location_unavailable"
    return out

  delta = (bnb_x - local_x) / width
  rms = float(np.sqrt(np.mean(delta * delta)))
  out["normalized_distance_rms"] = rms
  out["normalized_distance_euclidean"] = float(np.linalg.norm(delta))
  out["raw_distance_euclidean"] = float(np.linalg.norm(bnb_x - local_x))
  out["different_points"] = int(rms > loc_tol)
  if rms <= loc_tol:
    out["decision_class"] = ("same_location_similar_lcb" if
                             out["acq_winner_meaningful"] == "tie" else
                             "same_location_meaningful_lcb_gap")
  elif out["acq_winner_meaningful"] == "tie":
    out["decision_class"] = "different_location_similar_lcb"
  else:
    out["decision_class"] = "different_location_meaningful_lcb"
  return out


def decision_numeric_summary(base, records):
  """Descriptive counts and means; denominators are retained explicitly."""
  n = len(records)
  base["n"] = n
  def frac(count):
    return count / n if n else ""
  for category in DECISION_CLASSES:
    count = sum(r["decision_class"] == category for r in records)
    base[f"n_{category}"] = count
    base[f"rate_{category}"] = frac(count)
  located = [r for r in records if as_float(r.get("normalized_distance_rms")) is not None]
  base["n_distance_available"] = len(located)
  for key, name in (("normalized_distance_rms", "point_distance"),
                    ("acq_advantage", "lcb_advantage"),
                    ("selected_y_advantage", "selected_f_advantage"),
                    ("bo_advantage", "regret_reduction_advantage")):
    vals = [as_float(r.get(key)) for r in records]
    vals = [v for v in vals if v is not None]
    base[f"mean_{name}"] = float(np.mean(vals)) if vals else ""
    base[f"median_{name}"] = float(np.median(vals)) if vals else ""
  for prefix, field in (("lcb", "acq_winner_meaningful"),
                        ("selected_f", "selected_y_winner_meaningful"),
                        ("regret", "bo_winner_meaningful")):
    for label in ("bnb", "multistart", "tie"):
      count = sum(r.get(field) == label for r in records)
      base[f"{prefix}_{label}_n"] = count
      base[f"{prefix}_{label}_rate"] = frac(count)
  base["n_regret_tie_but_selected_f_differs"] = sum(
    r.get("bo_winner_meaningful") == "tie" and
    r.get("selected_y_winner_meaningful") != "tie" for r in records)
  base["n_both_fail_to_improve"] = sum(int(r.get("both_fail_to_improve") or 0) for r in records)
  return base


def decision_group_summaries(valid):
  dimensions = [
    ("problem", ("problem",)),
    ("problem_kernel", ("problem", "gp_kernel")),
    ("problem_kernel_nsamples", ("problem", "gp_kernel", "nsamples")),
    ("problem_kernel_beta", ("problem", "gp_kernel", "beta")),
    ("problem_kernel_nsamples_beta", ("problem", "gp_kernel", "nsamples", "beta")),
  ]
  result = []
  for group_name, columns in dimensions:
    groups = defaultdict(list)
    for r in valid:
      groups[tuple(r.get(col) for col in columns)].append(r)
    for group_values, rows in sorted(groups.items(), key=lambda item: str(item[0])):
      for subset_name, test in (
          ("all_valid", lambda r: True),
          ("different_location", lambda r: r.get("different_points") == 1),
          ("different_location_similar_lcb", lambda r: r["decision_class"] == "different_location_similar_lcb"),
          ("different_location_meaningful_lcb", lambda r: r["decision_class"] == "different_location_meaningful_lcb"),
          ("different_location_bnb_lower_lcb", lambda r: r.get("different_points") == 1 and r.get("acq_winner_meaningful") == "bnb"),
          ("different_location_local_lower_lcb", lambda r: r.get("different_points") == 1 and r.get("acq_winner_meaningful") == "multistart"),
      ):
        chosen = [r for r in rows if test(r)]
        base = {"grouping": group_name, "subset": subset_name}
        base.update(dict(zip(columns, group_values)))
        result.append(decision_numeric_summary(base, chosen))
  return result


def decision_quality_summaries(valid):
  results = []
  groups = defaultdict(list)
  for r in valid:
    if r["decision_class"] in ("excluded", "location_unavailable"):
      continue
    for scope in QUALITY_SCOPES:
      for metric in GP_FIELDS:
        stratum = r.get(f"{scope}_{metric}_stratum")
        if stratum in QUALITY_BINS:
          key = (r["problem"], r["gp_kernel"] if scope == "within_problem_kernel" else "ALL",
                 scope, metric, stratum)
          groups[key].append(r)
  for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
    for subset, chosen in (
        ("all_located", rows),
        ("different_location", [r for r in rows if r.get("different_points") == 1]),
        ("different_location_similar_lcb", [r for r in rows if r["decision_class"] == "different_location_similar_lcb"]),
        ("different_location_meaningful_lcb", [r for r in rows if r["decision_class"] == "different_location_meaningful_lcb"]),
    ):
      base = dict(zip(("problem", "gp_kernel", "quality_scope", "quality_metric",
                       "quality_stratum"), key))
      base["subset"] = subset
      results.append(decision_numeric_summary(base, chosen))
  return results


def decision_threshold_sensitivity(valid, tolerances):
  output = []
  for problem in sorted({r["problem"] for r in valid}):
    data = [r for r in valid if r["problem"] == problem and
            as_float(r.get("normalized_distance_rms")) is not None]
    for threshold in tolerances:
      different = [r for r in data if float(r["normalized_distance_rms"]) > threshold]
      same = len(data) - len(different)
      output.append({
        "problem": problem, "location_tolerance": threshold,
        "n_located": len(data), "n_same_location": same,
        "n_different_location": len(different),
        "n_different_similar_lcb": sum(r["acq_winner_meaningful"] == "tie" for r in different),
        "n_different_meaningful_lcb": sum(r["acq_winner_meaningful"] != "tie" for r in different),
        "n_different_regret_tie_selected_objective_differs": sum(
          r.get("bo_winner_meaningful") == "tie" and
          r.get("selected_y_winner_meaningful") != "tie" for r in different),
      })
  return output


def plot_selected_location_decisions(valid, output):
  """Diagnostic plots; do not pool Hartmann and Branin objective scales."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  output.mkdir(parents=True, exist_ok=True)
  for problem in sorted({r["problem"] for r in valid}):
    located = [r for r in valid if r["problem"] == problem and
               as_float(r.get("normalized_distance_rms")) is not None]
    if not located:
      continue
    kernels = sorted({r["gp_kernel"] for r in located})
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for kernel in kernels:
      rows = [r for r in located if r["gp_kernel"] == kernel and
              as_float(r.get("gp_rmse")) is not None]
      if not rows:
        continue
      # The log axis makes near-identical and separated points legible together.
      ax.scatter([float(r["gp_rmse"]) for r in rows],
                 [float(r["normalized_distance_rms"]) + 1e-10 for r in rows],
                 s=26, alpha=0.7, label=f"{kernel} (n={len(rows)})")
    ax.set_yscale("log")
    ax.set(xlabel="Initial GP RMSE", ylabel="RMS normalized point distance (+1e-10)",
           title=f"{problem}: acquisition sampling-point separation")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / f"{problem}_point_distance_vs_gp_rmse.png", dpi=180)
    plt.close(fig)

    distinct = [r for r in located if r.get("different_points") == 1]
    if distinct:
      fig, ax = plt.subplots(figsize=(8, 4.8))
      for kernel in kernels:
        rows = [r for r in distinct if r["gp_kernel"] == kernel]
        if not rows:
          continue
        ax.scatter([100 * float(r["normalized_acq_advantage"]) for r in rows],
                   [float(r["selected_y_advantage"]) for r in rows],
                   s=32, alpha=0.7, label=f"{kernel} (n={len(rows)})")
      ax.axhline(0, linestyle="--", color="gray", linewidth=1)
      ax.axvline(0, linestyle="--", color="gray", linewidth=1)
      ax.set(xlabel="Normalized LCB advantage (%; positive favors BnB)",
             ylabel="f(multistart point) - f(BnB point)",
             title=f"{problem}: distinct-point LCB vs true-objective advantage")
      ax.legend(fontsize=9)
      ax.grid(alpha=0.2)
      fig.tight_layout()
      fig.savefig(output / f"{problem}_lcb_vs_selected_objective_advantage.png", dpi=180)
      plt.close(fig)

      fig, ax = plt.subplots(figsize=(8, 4.8))
      for kernel in kernels:
        rows = [r for r in distinct if r["gp_kernel"] == kernel and
                as_float(r.get("gp_rmse")) is not None]
        if rows:
          ax.scatter([float(r["gp_rmse"]) for r in rows],
                     [float(r["selected_y_advantage"]) for r in rows],
                     s=32, alpha=0.7, label=f"{kernel} (n={len(rows)})")
      ax.axhline(0, linestyle="--", color="gray", linewidth=1)
      ax.set(xlabel="Initial GP RMSE", ylabel="f(multistart point) - f(BnB point)",
             title=f"{problem}: distinct-point objective advantage versus GP fit")
      ax.legend(fontsize=9)
      ax.grid(alpha=0.2)
      fig.tight_layout()
      fig.savefig(output / f"{problem}_selected_objective_advantage_vs_gp_rmse.png", dpi=180)
      plt.close(fig)

    counts = [[sum(r["gp_kernel"] == k and r["decision_class"] == cat for r in located)
               for cat in DECISION_CLASSES[:4]] for k in kernels]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bottoms = np.zeros(len(kernels))
    labels = ["Same point / similar LCB", "Same point / different LCB",
              "Different point / similar LCB", "Different point / different LCB"]
    for col, label in enumerate(labels):
      values = [row[col] for row in counts]
      ax.bar(kernels, values, bottom=bottoms, label=label)
      bottoms += np.asarray(values)
    ax.set(ylabel="Verified paired runs with available coordinates",
           title=f"{problem}: sampling-decision categories")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(output / f"{problem}_decision_categories_by_kernel.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)


def run_selected_location_analysis(classified, args, cutoffs, output):
  """Run the extended analysis on *all* pairs, not only the meaningful-gap subset."""
  import json
  runs_path = args.runs if args.runs is not None else args.pairs.parent / "runs.csv"
  if runs_path.exists():
    run_rows = read_csv(runs_path)
  elif args.runs is not None:
    raise ValueError(f"Specified runs.csv not found: {runs_path}")
  else:
    run_rows = []
  by_file, by_config = index_run_rows(run_rows)

  bounds_overrides = {}
  if args.bounds_json is not None:
    with args.bounds_json.open(encoding="utf-8") as stream:
      bounds_overrides = json.load(stream)
    if not isinstance(bounds_overrides, dict):
      raise ValueError("--bounds-json must contain a mapping from problem name to xlimits")
  cache = {}
  extended = [annotate_selected_location(rec, by_file, by_config, args.location_tol,
                                         bounds_overrides, args.run_json_root, cache)
              for rec in classified]
  valid = [r for r in extended if r["analysis_status"] != "excluded"]
  located = [r for r in valid if as_float(r.get("normalized_distance_rms")) is not None]
  diff = [r for r in located if r.get("different_points") == 1]
  same_lcb_diff_points = [r for r in diff if r["acq_winner_meaningful"] == "tie"]
  meaningful_diff_points = [r for r in diff if r["acq_winner_meaningful"] != "tie"]

  write_csv(output / "decision_pairs.csv", extended)
  write_csv(output / "decision_pairs_located.csv", located,
            fields=list(extended[0].keys()) if extended else None)
  write_csv(output / "decision_pairs_different_points_similar_lcb.csv",
            same_lcb_diff_points, fields=list(extended[0].keys()) if extended else None)
  write_csv(output / "decision_pairs_different_points_meaningful_lcb.csv",
            meaningful_diff_points, fields=list(extended[0].keys()) if extended else None)
  write_csv(output / "decision_pairs_location_unavailable.csv",
            [r for r in valid if r["decision_class"] == "location_unavailable"],
            fields=list(extended[0].keys()) if extended else None)
  write_csv(output / "decision_summary.csv", decision_group_summaries(valid))
  write_csv(output / "decision_by_gp_quality.csv", decision_quality_summaries(valid))
  loc_tols = sorted(set([args.location_tol] + [float(x.strip()) for x in
                         args.location_sensitivity_tols.split(",") if x.strip()]))
  if any(not math.isfinite(x) or x < 0 for x in loc_tols):
    raise ValueError("Location thresholds must be nonnegative finite numbers")
  write_csv(output / "location_threshold_sensitivity.csv",
            decision_threshold_sensitivity(valid, loc_tols))
  if args.plots:
    plot_selected_location_decisions(valid, output / "figures")

  counts = Counter(r["decision_class"] for r in valid)
  lines = [
    "", "## Additional selected-location analysis (v2)", "",
    f"- Coordinates source: `{runs_path}` ({len(run_rows)} successful/failed run records read).",
    f"- Normalized distance: sqrt(mean_j(((x_BnB[j]-x_local[j])/(upper[j]-lower[j]))^2)).",
    f"- Same-point threshold: {args.location_tol:g} (normalized RMS per coordinate).",
    "- Domain bounds: optional --bounds-json override; otherwise actual run.json xlimits if",
    "  accessible, otherwise standard Branin/Hartmann boxes. The `bounds_source` field records which.",
    f"- Verified pairs: {len(valid)}; distance available: {len(located)}.",
    f"- Same point / similar LCB: {counts['same_location_similar_lcb']}.",
    f"- Same point / meaningful LCB gap (inspect): {counts['same_location_meaningful_lcb_gap']}.",
    f"- Different points / similar LCB: {counts['different_location_similar_lcb']}.",
    f"- Different points / meaningful LCB: {counts['different_location_meaningful_lcb']}.",
    f"- Distance unavailable: {counts['location_unavailable']}.",
    "- Signed LCB and objective advantages are `local - BnB`: positive favors BnB.",
    "- These are descriptive differences, not statistically significant tests.",
    "- Objective evaluation is more informative than incumbent regret when both regret gains are zero.",
    "- The BnB incumbent is not assumed to have certified global LCB optimality.",
    "- Reuse of the same initial GP across betas produces dependent records.",
    "- Missing solver runs and any selection of meaningful-gap subsets can bias conclusions.",
  ]
  return lines


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("--pairs", type=Path, required=True,
                      help="Existing pairs.csv from the first postprocessor")
  parser.add_argument("--gp-fits", type=Path, default=None,
                      help="Optional gp_fits.csv; auto-detected beside pairs.csv")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--acq-rel-tol", type=float, default=0.01,
                      help="Minimum relative LCB separation (0.01 means 1 percent)")
  parser.add_argument("--acq-abs-tol", type=float, default=0.001,
                      help="Minimum absolute LCB separation")
  parser.add_argument("--obj-rel-tol", type=float, default=0.001,
                      help="Relative materiality threshold for objective comparisons")
  parser.add_argument("--obj-abs-tol", type=float, default=1e-6,
                      help="Absolute materiality threshold for objective comparisons")
  parser.add_argument("--sensitivity-rel-tols", default="0.001,0.005,0.01,0.02,0.05",
                      help="Comma-separated relative LCB thresholds for sensitivity")
  parser.add_argument("--runs", type=Path, default=None,
                      help="runs.csv containing selected_x; auto-detected beside pairs.csv")
  parser.add_argument("--bounds-json", type=Path, default=None,
                      help="Optional {problem: [[lower,upper], ...]} JSON bounds override")
  parser.add_argument("--run-json-root", type=Path, default=None,
                      help="Optional root for reading exact domain xlimits from run.json")
  parser.add_argument("--location-tol", type=float, default=0.001,
                      help="RMS normalized point distance below which locations are treated as same")
  parser.add_argument("--location-sensitivity-tols", default="0.0001,0.001,0.01",
                      help="Comma-separated distance thresholds for sensitivity analysis")
  parser.add_argument("--plots", action="store_true")
  args = parser.parse_args(argv)

  thresholds = sorted(set(float(s.strip()) for s in args.sensitivity_rel_tols.split(",") if s.strip()))
  if (not thresholds or any(not math.isfinite(x) or x < 0 for x in thresholds) or
      any(not math.isfinite(x) or x < 0 for x in
          (args.acq_rel_tol, args.acq_abs_tol, args.obj_rel_tol, args.obj_abs_tol))):
    parser.error("All thresholds must be nonnegative finite numbers")

  if not math.isfinite(args.location_tol) or args.location_tol < 0:
    parser.error("--location-tol must be a nonnegative finite number")
  if not args.pairs.exists():
    parser.error(f"pairs.csv not found: {args.pairs}")
  raw = read_csv(args.pairs)
  if not raw:
    parser.error(f"No rows in {args.pairs}")
  needed = ("pair_status", "initial_gp_matched", "bnb_selected_lcb",
            "multistart_selected_lcb", "bnb_selected_y",
            "multistart_selected_y", "initial_best", "gp_rmse", "gp_kernel",
            "problem", "nsamples", "seed", "beta")
  for col in needed:
    if col not in raw[0]:
      parser.error(f"Missing expected column in pairs.csv: {col}")

  gp_path = args.gp_fits if args.gp_fits is not None else args.pairs.parent / "gp_fits.csv"
  if gp_path.exists():
    fits = read_csv(gp_path)
    quality_source = str(gp_path)
  elif args.gp_fits is not None:
    parser.error(f"GP fits file not found: {gp_path}")
  else:
    fits = [r for r in raw if r.get("pair_status") == "ok"]
    quality_source = "matched pairs only (gp_fits.csv unavailable)"

  cutoffs, unique_fits = make_quality_cutoffs(fits)
  classified = []
  for row in raw:
    rec = classify_pair(row, args.acq_rel_tol, args.acq_abs_tol,
                        args.obj_rel_tol, args.obj_abs_tol)
    if rec["analysis_status"] in ("meaningful", "near_tie"):
      annotate_quality(rec, cutoffs)
    classified.append(rec)

  valid = [rec for rec in classified if rec["analysis_status"] in ("meaningful", "near_tie")]
  meaningful = [rec for rec in valid if rec["analysis_status"] == "meaningful"]
  invalid = [rec for rec in classified if rec["analysis_status"] == "excluded"]
  counterexamples = [rec for rec in meaningful if
                     rec["multistart_better_selected_y_despite_bnb_better_lcb"] or
                     rec["multistart_better_bo_despite_bnb_better_lcb"]]

  output = args.output_dir
  output.mkdir(parents=True, exist_ok=True)
  write_csv(output / "classified_pairs.csv", classified)
  write_csv(output / "meaningful_pairs.csv", meaningful,
            fields=list(classified[0].keys()) if classified else None)
  write_csv(output / "excluded_pairs.csv", invalid,
            fields=list(classified[0].keys()) if classified else None)
  write_csv(output / "bnb_lcb_better_but_local_objective_better.csv", counterexamples,
            fields=list(classified[0].keys()) if classified else None)

  dims = [
    ("problem_beta", ("problem", "beta")),
    ("problem_kernel_beta", ("problem", "gp_kernel", "beta")),
    ("problem_kernel_size_beta", ("problem", "gp_kernel", "nsamples", "beta")),
  ]
  summaries = summarize_by_groups(meaningful, dims)
  quality = quality_summary(meaningful)
  sensitivity = threshold_sensitivity(valid, thresholds, args.acq_abs_tol,
                                      args.obj_rel_tol, args.obj_abs_tol)
  write_csv(output / "meaningful_group_summary.csv", summaries,
            fields=["grouping", "problem", "gp_kernel", "nsamples", "beta", "acq_winner", "n",
                    "bo_advantage_mean", "bo_advantage_median", "selected_y_advantage_mean",
                    "selected_y_advantage_median", "normalized_acq_advantage_mean",
                    "normalized_acq_advantage_median", "bo_bnb_n", "bo_bnb_rate",
                    "bo_multistart_n", "bo_multistart_rate", "bo_tie_n", "bo_tie_rate",
                    "selected_y_bnb_n", "selected_y_bnb_rate", "selected_y_multistart_n",
                    "selected_y_multistart_rate", "selected_y_tie_n", "selected_y_tie_rate",
                    "multistart_better_bo_despite_bnb_lcb_n",
                    "multistart_better_selected_y_despite_bnb_lcb_n"])
  write_csv(output / "quality_conditioned.csv", quality,
            fields=["grouping", "problem", "gp_kernel", "beta", "quality_scope",
                    "quality_metric", "quality_stratum", "acq_winner", "n",
                    "bo_advantage_mean", "bo_advantage_median", "selected_y_advantage_mean",
                    "selected_y_advantage_median", "normalized_acq_advantage_mean",
                    "normalized_acq_advantage_median", "bo_bnb_n", "bo_bnb_rate",
                    "bo_multistart_n", "bo_multistart_rate", "bo_tie_n", "bo_tie_rate",
                    "selected_y_bnb_n", "selected_y_bnb_rate", "selected_y_multistart_n",
                    "selected_y_multistart_rate", "selected_y_tie_n", "selected_y_tie_rate",
                    "multistart_better_bo_despite_bnb_lcb_n",
                    "multistart_better_selected_y_despite_bnb_lcb_n"])
  write_csv(output / "threshold_sensitivity.csv", sensitivity)
  cutoff_rows = [{"quality_scope": scope, "problem": key[0],
                  "gp_kernel": key[1] if len(key) == 2 else "ALL",
                  "metric": metric, "q33": val[0], "q67": val[1], "unique_gp_fits": val[2]}
                 for (scope, key, metric), val in cutoffs.items()]
  write_csv(output / "quality_cutoffs.csv", cutoff_rows,
            fields=["quality_scope", "problem", "gp_kernel", "metric",
                    "q33", "q67", "unique_gp_fits"])

  if args.plots:
    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    figure_scatter(meaningful, fig_dir)
    figure_outcomes_by_quality(meaningful, fig_dir)
    figure_threshold_sensitivity(sensitivity, fig_dir)
    figure_acquisition_gap_vs_bo(meaningful, fig_dir)
    figure_bnb_lower_selected_objective(meaningful, fig_dir)

  reasons = Counter(x["analysis_reason"] for x in invalid)
  lines = [
    "# Meaningful acquisition-gap analysis (exploratory)",
    "",
    "## Settings and sample sizes",
    f"- Input: `{args.pairs}`",
    f"- GP-quality cutoff source: `{quality_source}` ({unique_fits} distinct initial GP fits)",
    f"- LCB gap must exceed `max({args.acq_abs_tol:g}, {args.acq_rel_tol:g} * max(1, |LCB_BnB|, |LCB_local|))`.",
    f"- Material objective difference must exceed `max({args.obj_abs_tol:g}, {args.obj_rel_tol:g} * max(1, |f_initial|, |f_BnB|, |f_local|))`.",
    f"- Paired rows in input: **{len(raw)}**.",
    f"- Verified one-step pairs: **{len(valid)}**.",
    f"- Meaningfully different LCB values: **{len(meaningful)}**.",
    f"- Near-tied LCB values: **{len(valid) - len(meaningful)}**.",
    f"- Excluded incomplete/unverified pairs: **{len(invalid)}**.",
    "",
    "## Meaningful acquisition comparisons by problem",
    "",
    "| Problem | Meaningful pairs | BnB lower LCB | Multistart lower LCB | BnB lower LCB and BO BnB win / local win / tie |",
    "|---|---:|---:|---:|---|",
  ]
  for problem in sorted({r["problem"] for r in valid}):
    subset = [r for r in meaningful if r["problem"] == problem]
    bnb = [r for r in subset if r["acq_winner_meaningful"] == "bnb"]
    local = [r for r in subset if r["acq_winner_meaningful"] == "multistart"]
    bo_counts = Counter(r["bo_winner_meaningful"] for r in bnb)
    lines.append(f"| {problem} | {len(subset)} | {len(bnb)} | {len(local)} | "
                 f"{bo_counts['bnb']} / {bo_counts['multistart']} / {bo_counts['tie']} |")
  lines += [
    "",
    "## Interpretation safeguards",
    "",
    "- These are conditional, descriptive comparisons, **not hypothesis tests**.",
    "- BnB's lower achieved LCB is not a certificate of global optimality.",
    "- Conditioning on an acquisition gap selects a nonrandom subset; record denominators.",
    "- BO regret improvements often tie at zero. The selected objective-value comparison",
    "  can distinguish decisions even when neither improves the incumbent.",
    "- GP-quality tertiles are relative *within a problem* or *within a problem and kernel*;",
    "  they do not establish absolute calibration. Higher RMSE or calibration error is worse.",
    "- Repeated seeds across betas share initial GP observations; they are not independent replicates.",
    "- Missing or failed pairs may bias conditional results. See `excluded_pairs.csv`.",
    "- A one-step objective evaluation cannot assess the long-term value of exploration.",
  ]
  if reasons:
    lines += ["", "## Exclusion reasons", ""]
    lines += [f"- {key}: {n}" for key, n in sorted(reasons.items())]
  lines.extend(run_selected_location_analysis(classified, args, cutoffs, output))
  (output / "README_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
  print(f"Read {len(raw)} pairs, {len(valid)} valid one-step pairs, "
        f"{len(meaningful)} with meaningful LCB separation.")
  print(f"Wrote results to {output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
