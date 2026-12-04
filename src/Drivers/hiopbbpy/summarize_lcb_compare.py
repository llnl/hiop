#!/usr/bin/env python3
"""Summarize coupled multistart/BnB LCB experiments (standard library only)."""
import argparse
import csv
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

CONFIG = ("problem", "nx", "nsamples", "maxboiter", "kernel", "nretraingp",
          "optmode", "bnbtol", "relbnbtol", "bnbmaxiter", "bnbmaxtime",
          "num_workers", "n_start", "beta")
META = (*CONFIG, "seed")
REQUIRED = {"iteration", "lcb_ms", "lcb_bnb", "lcb_lb", "bnb_lub",
            "bnb_certified", "bnb_has_incumbent", "ms_feasible", "bnb_feasible",
            "bnb_stop_reason", "bnb_gap", "bnb_time", "bnb_walltime", "error"}
COUNTS = ("rows", "paired", "bnb_wins", "ties", "bnb_worse", "certified",
          "certified_consistent", "certified_worse", "certified_worse_beyond_tol",
          "bound_violations", "lub_mismatches", "certificate_inconsistent",
          "no_incumbent", "nonfinite", "infeasible", "exceptions", "worker_failure",
          "max_time", "max_iter", "uncertified", "invalid_rows", "partial_ms", "flagged_rows")


def num(row, key):
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return math.nan


def integer(row, key):
    value = num(row, key)
    return int(value) if math.isfinite(value) and value.is_integer() else None


def boolean(row, key):
    text = str(row.get(key, "")).strip().lower()
    return True if text in {"true", "1"} else False if text in {"false", "0"} else None


def finite(*values):
    return all(math.isfinite(v) for v in values)


def rate(n, d):
    return 100.0 * n / d if d else None


def mean(values):
    return stats.fmean(values) if values else None


def same_meta(a, b, key):
    if key in ("problem", "kernel"):
        return a.get(key) == b.get(key)
    return num(a, key) == num(b, key)


def read_csv(path):
    """Keep the readable prefix even if the last row was interrupted."""
    rows, issue = [], ""
    if not path.is_file():
        return rows, "missing CSV"
    try:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, strict=True)
            if not REQUIRED.issubset(reader.fieldnames or ()) or not set(META).issubset(reader.fieldnames or ()):
                return rows, "missing or incompatible CSV header"
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    issue = "truncated/malformed CSV row"
                    break
                rows.append(row)
    except (OSError, csv.Error, UnicodeError) as exc:
        issue = f"CSV read error: {exc}"
    return rows, issue


def discover(root):
    """Use manifests to include jobs with no data; also accept standalone CSVs."""
    runs = {}
    manifests = sorted(root.rglob("manifest.csv")) if root.is_dir() else []
    if root.is_file() and root.name == "manifest.csv":
        manifests = [root]
    for manifest in manifests:
        with manifest.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path = (manifest.parent / row["relative_csv"]).resolve()
                runs[path] = (row, str(manifest.parent.resolve()), True)
    if root.is_file():
        paths = [] if root.name == "manifest.csv" else [root]
    else:
        paths = sorted(root.rglob("*.csv"))
    for path in paths:
        path = path.resolve()
        if path in runs or path.name == "manifest.csv":
            continue
        # Ignore unrelated CSVs and our own generated summaries.
        try:
            with path.open(newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
        except (OSError, csv.Error, UnicodeError):
            continue
        if not REQUIRED.issubset(header) or not set(META).issubset(header):
            continue
        rows, _ = read_csv(path)
        campaign = path.parent.parent if path.parent.name.startswith("seed_") else path.parent
        runs[path] = (rows[0] if rows else {}, str(campaign), False)
    return sorted(runs.items(), key=lambda p: str(p[0]))


def compare_row(row, atol, rtol):
    """Recompute all comparisons from the raw values; do not trust cached gaps."""
    c, values, flags = Counter(), defaultdict(list), []
    c["rows"] = 1
    ms, bnb, lb, ub, gap = (num(row, k) for k in
                           ("lcb_ms", "lcb_bnb", "lcb_lb", "bnb_lub", "bnb_gap"))
    ms_ok, bnb_ok = boolean(row, "ms_feasible"), boolean(row, "bnb_feasible")
    incumbent, cert = boolean(row, "bnb_has_incumbent"), boolean(row, "bnb_certified")
    reason = row.get("bnb_stop_reason", "")
    scale = max([1.0, *(abs(x) for x in (ms, bnb) if math.isfinite(x))])
    tol = atol + rtol * scale
    delta = ms - bnb if finite(ms, bnb) else math.nan
    upper = ms - lb if finite(ms, lb) else math.nan
    cert_tol = math.nan

    def flag(key, label=None):
        c[key] += 1
        flags.append(label or key)

    for key in ("ms_time", "bnb_time", "bnb_walltime", "bnb_num_branches"):
        val = num(row, key)
        if math.isfinite(val) and val >= 0:
            values[key].append(val)
    successes, starts = integer(row, "ms_n_success"), integer(row, "n_start")
    if successes is not None and starts is not None and successes < starts:
        c["partial_ms"] = 1
    if reason == "exception" or row.get("error"):
        flag("exceptions", "bnb_exception")
        c["flagged_rows"] = 1
        return c, values, flags, delta, upper, cert_tol
    if reason in ("worker_failure", "max_time", "max_iter"):
        c[reason] = 1
        if reason == "worker_failure":
            flags.append("worker_failure")
    if cert is True:
        c["certified"] = 1
    elif cert is False:
        c["uncertified"] = 1
    if None in (ms_ok, bnb_ok, incumbent, cert):
        flag("invalid_rows", "invalid_boolean_field")
    if incumbent is False:
        flag("no_incumbent", "no_bnb_incumbent")
    if ms_ok is False or bnb_ok is False:
        flag("infeasible", "infeasible_point")
    if not finite(ms, bnb, lb, ub, gap):
        flag("nonfinite", "nonfinite_lcb_or_bound")

    # Win/tie/worse rates use only two finite, feasible, genuine incumbents.
    paired = ms_ok is True and bnb_ok is True and incumbent is True and finite(ms, bnb)
    if paired:
        c["paired"] = 1
        values["delta"].append(delta)
        values["gain"].append(max(0.0, delta))
        values["scaled_gain"].append(max(0.0, delta) / scale)
        values["loss"].append(max(0.0, -delta))
        if delta > tol:
            c["bnb_wins"] = 1
        elif delta < -tol:
            flag("bnb_worse", "bnb_worse_than_ms")
            if cert is True:
                c["certified_worse"] = 1
        else:
            c["ties"] = 1

    # Any feasible point is a witness against an excessive lower bound.
    witnesses = [v for v, ok in ((ms, ms_ok), (bnb, bnb_ok)) if ok is True and math.isfinite(v)]
    bound_bad = False
    if math.isfinite(lb) and witnesses:
        best = min(witnesses)
        bound_tol = atol + rtol * max(1.0, abs(lb), abs(best))
        if lb > best + bound_tol:
            flag("bound_violations", "lower_bound_exceeds_feasible_lcb")
            bound_bad = True
        elif ms_ok is True and math.isfinite(ms):
            values["ms_gap_ub"].append(max(0.0, upper))
    lub_bad = False
    if incumbent is True and finite(bnb, ub):
        lub_tol = atol + rtol * max(1.0, abs(bnb), abs(ub))
        if abs(bnb - ub) > lub_tol:
            flag("lub_mismatches", "bnb_lub_mismatch")
            lub_bad = True
    # Match AsyncLeafPartition.optimality_tolerance in the source branch.
    abs_req, rel_req = num(row, "bnbtol"), num(row, "relbnbtol")
    if finite(ub, lb, abs_req, rel_req) and min(abs_req, rel_req) >= 0:
        cert_tol = max(abs_req, rel_req * max(1.0, abs(ub), abs(lb)))
    if cert is True:
        check_tol = atol + rtol * max([1.0, *(abs(x) for x in (ub, lb, gap) if math.isfinite(x))])
        gap_bad = (not finite(ub, lb, gap, cert_tol) or
                   gap < -check_tol or abs(gap - (ub - lb)) > check_tol or
                   ub - lb > cert_tol + check_tol)
        beyond = paired and finite(cert_tol) and -delta > cert_tol + tol
        if beyond:
            flag("certified_worse_beyond_tol", "certified_worse_beyond_solver_tol")
        if (gap_bad or bound_bad or lub_bad or beyond or incumbent is not True
                or bnb_ok is not True or not finite(bnb)):
            flag("certificate_inconsistent", "inconsistent_certificate")
        else:
            c["certified_consistent"] = 1
    if flags:
        c["flagged_rows"] = 1
    return c, values, flags, delta, upper, cert_tol


def merge_values(dst, src):
    for k, v in src.items():
        dst[k].extend(v)


def metrics(c, values):
    v = values
    return {**{k: c[k] for k in COUNTS},
            "win_pct": rate(c["bnb_wins"], c["paired"]),
            "worse_pct": rate(c["bnb_worse"], c["paired"]),
            "certified_pct": rate(c["certified_consistent"], c["rows"]),
            "mean_signed_gap": mean(v["delta"]),
            "mean_positive_gap": mean(v["gain"]),
            "max_positive_gap": max(v["gain"], default=None),
            "mean_scaled_gain": mean(v["scaled_gain"]),
            "max_bnb_worse_gap": max(v["loss"], default=None),
            "mean_ms_gap_ub": mean(v["ms_gap_ub"]),
            "max_ms_gap_ub": max(v["ms_gap_ub"], default=None),
            "mean_ms_s": mean(v["ms_time"]),
            "mean_bnb_s": mean(v["bnb_walltime"]),
            "total_bnb_s": sum(v["bnb_walltime"]) if v["bnb_walltime"] else None,
            "median_bnb_s": stats.median(v["bnb_walltime"]) if v["bnb_walltime"] else None,
            "mean_bnb_branches": mean(v["bnb_num_branches"])}


def write_table(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="campaign, parent of campaigns, manifest, or individual comparison CSV")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--atol", type=float, default=1e-8, help="absolute comparison noise tolerance")
    p.add_argument("--rtol", type=float, default=1e-6, help="relative comparison noise tolerance")
    args = p.parse_args()
    if not args.root.exists() or not finite(args.atol, args.rtol) or min(args.atol, args.rtol) < 0:
        p.error("existing root and finite nonnegative tolerances required")
    runs = discover(args.root)
    if not runs:
        p.error("no comparison CSVs or manifest entries found")
    out = args.output_dir or ((args.root if args.root.is_dir() else args.root.parent) / "summary")
    out.mkdir(parents=True, exist_ok=True)
    run_rows, flag_rows, config_rows = [], [], []
    groups = {}
    for path, (metadata, campaign, planned) in runs:
        rows, issue = read_csv(path)
        meta = {k: metadata.get(k, "") for k in META}
        expected = integer(meta, "maxboiter")
        status_path = Path(str(path) + ".status")
        try:
            job_status = status_path.read_text().strip() if status_path.exists() else "unknown"
        except OSError:
            job_status = "unknown"
        c, values, seen = Counter(), defaultdict(list), set()
        for row in rows:
            i = integer(row, "iteration")
            valid_id = (i is not None and i >= 1 and (expected is None or i <= expected) and i not in seen)
            metadata_ok = all(same_meta(row, meta, k) for k in META)
            if not valid_id or not metadata_ok:
                c["invalid_rows"] += 1
                c["flagged_rows"] += 1
                flag_rows.append({**meta, "campaign": campaign, "csv": str(path), "iteration": row.get("iteration"),
                                  "flags": "duplicate_or_invalid_iteration" if not valid_id else "metadata_mismatch"})
                continue
            seen.add(i)
            counts, vals, flags, delta, upper, cert_tol = compare_row(row, args.atol, args.rtol)
            c.update(counts)
            merge_values(values, vals)
            if flags:
                flag_rows.append({**meta, "campaign": campaign, "csv": str(path), "iteration": i,
                    "flags": ";".join(flags), "lcb_ms": row.get("lcb_ms"), "lcb_bnb": row.get("lcb_bnb"),
                    "lcb_lb": row.get("lcb_lb"), "bnb_lub": row.get("bnb_lub"), "ms_bnb_gap": delta,
                    "ms_gap_ub": upper, "cert_tol": cert_tol, "bnb_gap": row.get("bnb_gap"),
                    "bnb_certified": row.get("bnb_certified"), "bnb_stop_reason": row.get("bnb_stop_reason"),
                    "error": row.get("error", "")})
        all_rows = expected is not None and seen == set(range(1, expected + 1)) and not issue and not c["invalid_rows"] and not c["exceptions"]
        if job_status.startswith("exit:") and job_status != "exit:0":
            status = "job_failed"
        elif not path.exists():
            status = "missing"
        elif all_rows and (job_status == "exit:0" or (not planned and job_status == "unknown")):
            status = "complete" if job_status == "exit:0" else "complete_rows_unverified"
        elif all_rows:
            status = "complete_rows_unconfirmed"
        else:
            status = "incomplete"
        complete = status in ("complete", "complete_rows_unverified")
        row = {**meta, "campaign": campaign, "csv": str(path), "status": status,
               "job_status": job_status, "csv_issue": issue, "expected_iterations": expected,
               "missing_iterations": expected - len(seen) if expected is not None else None,
               **metrics(c, values)}
        run_rows.append(row)
        key = (campaign, *(meta[k] for k in CONFIG))
        if key not in groups:
            groups[key] = {"counts": Counter(), "values": defaultdict(list), "runs": 0,
                           "complete": 0, "expected": 0, "failed": 0, "missing": 0}
        g = groups[key]
        g["counts"].update(c); merge_values(g["values"], values)
        g["runs"] += 1; g["complete"] += int(complete)
        g["expected"] += expected or 0
        g["failed"] += int(status == "job_failed"); g["missing"] += int(status == "missing")
    for key, g in groups.items():
        config_rows.append({"campaign": key[0], **dict(zip(CONFIG, key[1:])), "runs": g["runs"],
            "complete_runs": g["complete"], "failed_runs": g["failed"], "missing_runs": g["missing"],
            "expected_iterations": g["expected"], **metrics(g["counts"], g["values"])})
    def rank(r):
        return (r["win_pct"] is None, -(r["win_pct"] or 0), -(r["mean_scaled_gain"] or 0))
    config_rows.sort(key=rank)
    run_rows.sort(key=rank)
    flag_columns = [*META, "campaign", "csv", "iteration", "flags", "lcb_ms", "lcb_bnb", "lcb_lb",
                    "bnb_lub", "ms_bnb_gap", "ms_gap_ub", "cert_tol", "bnb_gap", "bnb_certified", "bnb_stop_reason", "error"]
    write_table(out / "run_summary.csv", run_rows)
    write_table(out / "configuration_summary.csv", config_rows)
    write_table(out / "flagged_iterations.csv", flag_rows, flag_columns)
    def fmt(v):
        return "-" if v is None else f"{v:.3g}"
    print(f"Found {len(run_rows)} runs in {len(config_rows)} configurations; {len(flag_rows)} flagged iteration rows.")
    print("Ranked by observed BnB win rate (not by true objective quality):")
    print(f"{'problem/kernel':27s} {'n0':>4s} {'BO':>4s} {'done':>6s} {'pairs':>6s} {'win%':>7s} {'worse':>6s} {'cert%':>7s} {'bound':>6s} {'badcert':>7s} {'mean gain':>10s} {'BnB s':>10s}")
    for r in config_rows:
        label = f"{r['problem']}/{r['kernel']}"
        done = f"{r['complete_runs']}/{r['runs']}"
        print(f"{label:27s} {r['nsamples']:>4s} {r['maxboiter']:>4s} {done:>6s} {r['paired']:6d} {fmt(r['win_pct']):>7s} {r['bnb_worse']:6d} {fmt(r['certified_pct']):>7s} {r['bound_violations']:6d} {r['certificate_inconsistent']:7d} {fmt(r['mean_positive_gap']):>10s} {fmt(r['mean_bnb_s']):>10s}")
    print(f"Detailed CSVs: {out.resolve()}")
    if any(r["status"] not in ("complete", "complete_rows_unverified") for r in run_rows):
        print("WARNING: missing, incomplete, failed, or unconfirmed runs; inspect run_summary.csv before interpreting rankings.")
    if any(r["certificate_inconsistent"] or r["bound_violations"] for r in run_rows):
        print("WARNING: numerical/certificate inconsistencies; inspect flagged_iterations.csv.")


if __name__ == "__main__":
    main()
