"""Candidate against baseline by METRICS.md: paired differences, headline verdicts, guardrails, the final verdict."""

import json

import numpy as np

from hbench import aggregate, costrecord, lines, paths, scoring

DECISIONS = paths.TABLES / "DECISIONS.json"


def decisions() -> dict:
    return json.loads(DECISIONS.read_text()) if DECISIONS.exists() else {}


def _load(method: str, split: str) -> dict:
    path = scoring.score_dir(method, split) / "metrics.json"
    if not path.exists():
        raise SystemExit(f"no scores for {method} on {split}: run score.py first")
    return json.loads(path.read_text())


def _paired(base: dict, cand: dict, track: str, key: str, idx=None) -> dict:
    """Mean over shared clips of cand - base, with the paired bootstrap interval."""
    b, c = base["tracks"][track]["per_clip"], cand["tracks"][track]["per_clip"]
    clips = sorted(set(b) & set(c))
    diff = np.array(
        [c[k].get(key, np.nan) - b[k].get(key, np.nan) for k in clips], float
    )
    idx = aggregate.draws(len(clips)) if idx is None else idx
    return aggregate.mean_with_interval(diff, idx)


def _jitter_shared(base_m: str, cand_m: str, split: str, track: str, key: str) -> dict:
    """D1 / D1b p95 of both on the triples both have, per clip, and the paired difference."""
    base_d = np.load(scoring.score_dir(base_m, split) / f"detail_{track}.npz")
    cand_d = np.load(scoring.score_dir(cand_m, split) / f"detail_{track}.npz")
    clips = sorted(
        {k.split("/")[0] for k in base_d.files}
        & {k.split("/")[0] for k in cand_d.files}
    )
    bv, cv = [], []
    for clip in clips:
        b, c = base_d[f"{clip}/{key}"], cand_d[f"{clip}/{key}"]
        shared = np.isfinite(b) & np.isfinite(c)
        bv.append(np.percentile(b[shared], 95) if shared.any() else np.nan)
        cv.append(np.percentile(c[shared], 95) if shared.any() else np.nan)
    bv, cv = np.array(bv), np.array(cv)
    idx = aggregate.draws(len(clips))
    return {
        "base": aggregate.mean_with_interval(bv, idx),
        "cand": aggregate.mean_with_interval(cv, idx),
        "diff": aggregate.mean_with_interval(cv - bv, idx),
    }


def _calib_paired(
    base_m: str, cand_m: str, split: str, track: str, threshold: str = "5"
) -> dict:
    """SN-Calib line accuracy (mean of the three views) of both and the paired difference over images."""
    b = np.load(scoring.score_dir(base_m, split) / "per_image.npz")
    c = np.load(scoring.score_dir(cand_m, split) / "per_image.npz")
    j = [f"{t:g}" for t in lines.THRESHOLDS_PX].index(threshold)
    keep = b[f"{track}/keep"]
    views = b[f"{track}/views"][keep]
    ba, ca = b[f"{track}/acc"][keep, j], c[f"{track}/acc"][keep, j]
    idx = aggregate.draws(len(keep))
    rb, rc = aggregate.view_mean(ba, views, idx), aggregate.view_mean(ca, views, idx)
    return {
        "base": rb["mean"]["value"],
        "cand": rc["mean"]["value"],
        "diff_boot": rc["_boot_mean"] - rb["_boot_mean"],
        "base_worst": rb["worst"]["value"],
        "cand_worst": rc["worst"]["value"],
        "diff_worst_boot": rc["_boot_worst"] - rb["_boot_worst"],
    }


def verdict(diff: float, low: float, high: float, min_effect: float, up: bool) -> str:
    """'improves', 'worse' or 'neutral' by METRICS.md's Headline rule."""
    sign = 1 if up else -1
    gain = sign * diff
    excludes_zero = low > 0 if up else high < 0
    if gain >= min_effect and excludes_zero:
        return "improves"
    if -gain > min_effect / 2:
        return "worse"
    return "neutral"


def compare(base_m: str, cand_m: str, held_out: bool = False) -> dict:
    gsr, calib = ("test", "calib-test") if held_out else ("valid", "calib-valid")
    base, cand = _load(base_m, gsr), _load(cand_m, gsr)
    _load(base_m, calib), _load(cand_m, calib)  # both scored on SN-Calib too
    dec = decisions()
    out = {
        "base": base_m,
        "candidate": cand_m,
        "splits": [gsr, calib],
        "headline": {},
        "guardrails": {},
    }
    bf, cf = base["tracks"]["final"]["aggregate"], cand["tracks"]["final"]["aggregate"]
    missing: list[str] = []  # what keeps the verdict from being True or False

    # 1, 2: AUC5 and p90
    p90_effect = dec.get("p90_min_effect_m", 0.1 * bf["A3_p90"]["value"])
    for key, min_effect, up in (("A2_auc5", 0.02, True), ("A3_p90", p90_effect, False)):
        d = _paired(base, cand, "final", key)
        out["headline"][key] = {
            "base": bf[key]["value"], "cand": cf[key]["value"], "diff": d, "min_effect": min_effect,
            "verdict": verdict(d["value"], d["low"], d["high"], min_effect, up),
        }  # fmt: skip
    # 3: line accuracy@5, mean of GSR and SN-Calib (both paired)
    g = _paired(base, cand, "final", "B1_acc@5")
    gidx = aggregate.draws(len(base["tracks"]["final"]["per_clip"]))
    gb = np.array(
        [
            v.get("B1_acc@5", np.nan)
            for v in base["tracks"]["final"]["per_clip"].values()
        ]
    )
    gc = np.array([cand["tracks"]["final"]["per_clip"].get(k, {}).get("B1_acc@5", np.nan)
                   for k in base["tracks"]["final"]["per_clip"]])  # fmt: skip
    with np.errstate(invalid="ignore"):
        g_boot = np.nanmean((gc - gb)[gidx], axis=1)
    cal = _calib_paired(base_m, cand_m, calib, "final")
    diff = (g["value"] + (cal["cand"] - cal["base"])) / 2
    low, high = aggregate.interval((g_boot + cal["diff_boot"]) / 2)
    out["headline"]["B1_acc@5_mean"] = {
        "base": (bf["B1_acc@5"]["value"] + cal["base"]) / 2,
        "cand": (cf["B1_acc@5"]["value"] + cal["cand"]) / 2,
        "diff": {"value": diff, "low": low, "high": high},
        "min_effect": 0.02,
        "verdict": verdict(diff, low, high, 0.02, True),
    }
    # 4: jitter p95 on shared triples (D1, or D1b by the D1b rule)
    jitter_key = dec.get("jitter_headline", "D1")
    j = _jitter_shared(base_m, cand_m, gsr, "final", jitter_key.lower())
    v = verdict(
        j["diff"]["value"],
        j["diff"]["low"],
        j["diff"]["high"],
        0.2 * j["base"]["value"],
        False,
    )
    if jitter_key == "D1" and v == "improves":
        jb = _jitter_shared(base_m, cand_m, gsr, "final", "d1b")
        if jb["diff"]["value"] > 0:
            v = "neutral (D1b worse than B0's)"
    out["headline"]["jitter_p95"] = {
        "metric": jitter_key,
        **j,
        "min_effect": 0.2 * j["base"]["value"],
        "verdict": v,
    }
    # 5: cost (accepted only when measured on a quiet machine, see cost_status)
    gpu_records = _cost_record(base_m, "gpu"), _cost_record(cand_m, "gpu")
    cost_b, problem_b = cost_status(gpu_records[0])
    cost_c, problem_c = cost_status(gpu_records[1])
    if why := costrecord.same_protocol(
        *gpu_records
    ):  # before the load checks: no acceptance bridges it
        cost_b = cost_c = None
        problem_c = why
    for who, problem in ((base_m, problem_b), (cand_m, problem_c)):
        if problem:
            missing.append(f"cost gpu of {who}: {problem}")
    if cost_b and cost_c:
        improves = (
            cost_c["highest_p50"] < cost_b["lowest_p50"]
            and cost_c["p50"] <= 0.8 * cost_b["p50"]
        )
        worse = cost_c["p50"] > 1.1 * cost_b["p50"]
        out["headline"]["cost_gpu_p50"] = {"base": cost_b["p50"], "cand": cost_c["p50"],
                                           "verdict": "improves" if improves else "worse" if worse else "neutral"}  # fmt: skip
    else:
        out["headline"]["cost_gpu_p50"] = {"verdict": "not measured"}

    # the candidate's causal track through the baseline's smoother, against B0 (informational)
    out["shared_smoother"] = {
        key: _paired(base, cand, "shared", key)
        for key in ("A2_auc5", "A3_p90", "D1b_p95")
    }

    # guardrails
    gr = out["guardrails"]

    def check(name, ok, base_v, cand_v, limit):
        gr[name] = {"base": base_v, "cand": cand_v, "limit": limit, "holds": bool(ok)}

    for key in ("C1_availability", "C1c_valid", "D1_coverage", "F1b_coverage"):
        b, c = bf[key]["value"], cf[key]["value"]
        check(key, c >= b - 0.01, b, c, "no more than 1 point below B0")
    b, c = bf["C2_gross"]["value"], cf["C2_gross"]["value"]
    check("C2_gross", c <= b + 0.003, b, c, "no more than 0.3 points above B0")
    b, c = bf["C3_beyond_horizon"]["value"], cf["C3_beyond_horizon"]["value"]
    if dec.get("C3_limit") == "not worse than B0":
        check("C3_beyond_horizon", c <= b, b, c, "not worse than B0 (B0 misses 0.5%)")
    else:
        check("C3_beyond_horizon", c <= 0.005, b, c, "at most 0.5%")
    for key, factor in (
        ("D3_motion_p90", 1.10),
        ("A6_penalty_p90", 1.10),
        ("A6_far_p90", 1.10),
        ("F1_speed_mae", 1.05),
    ):
        b, c = bf[key]["value"], cf[key]["value"]
        check(
            key, c <= factor * b, b, c, f"at most {round((factor - 1) * 100)}% above B0"
        )
    b, c = bf["A9_iou"]["value"], cf["A9_iou"]["value"]
    check("A9_iou", c >= b - 0.02, b, c, "no more than 2 points below B0")
    cal10 = _calib_paired(base_m, cand_m, calib, "final", "10")
    check("H1_worst_view@10", cal10["cand_worst"] >= cal10["base_worst"] - 0.02, cal10["base_worst"],
          cal10["cand_worst"], "no more than 2 points below B0")  # fmt: skip
    b, c = bf["F3_implausible_speed"]["value"], cf["F3_implausible_speed"]["value"]
    check(
        "F3_implausible_speed", c <= b + 0.001, b, c, "no more than 0.1 point above B0"
    )
    for track in ("final", "causal"):
        bc5, cc5 = (
            base["tracks"][track].get("C5") or {},
            cand["tracks"][track].get("C5") or {},
        )
        if bc5 and cc5:
            ok = (
                cc5["recovery_median_s"] <= bc5["recovery_median_s"] + 0.5
                and cc5["recovery_worst_s"] <= bc5["recovery_worst_s"]
            )
            check(f"C5_{track}", ok, [bc5["recovery_median_s"], bc5["recovery_worst_s"]],
                  [cc5["recovery_median_s"], cc5["recovery_worst_s"]], "median within 0.5 s; worst pair not worse")  # fmt: skip
        elif not held_out:
            missing.append(
                f"C5 cut pairs ({track}): not scored (run.py on valid without --clips)"
            )
            gr[f"C5_{track}"] = {"holds": None, "limit": "median within 0.5 s; worst pair not worse",
                                 "note": "cut pairs not scored"}  # fmt: skip
    bc, cc = (
        base["tracks"]["causal"]["aggregate"],
        cand["tracks"]["causal"]["aggregate"],
    )
    ok = (cc["A2_auc5"]["value"] >= bc["A2_auc5"]["value"] - 0.01
          and cc["A3_p90"]["value"] <= 1.05 * bc["A3_p90"]["value"]
          and cc["D3_motion_p90"]["value"] <= 1.10 * bc["D3_motion_p90"]["value"])  # fmt: skip
    check("causal_track", ok, [bc[k]["value"] for k in ("A2_auc5", "A3_p90", "D3_motion_p90")],
          [cc[k]["value"] for k in ("A2_auc5", "A3_p90", "D3_motion_p90")],
          "AUC5 -0.01, p90 +5%, D3 +10% at most")  # fmt: skip
    cpu_records = _cost_record(base_m, "cpu"), _cost_record(cand_m, "cpu")
    cpu_b, cpu_problem_b = cost_status(cpu_records[0])
    cpu_c, cpu_problem_c = cost_status(cpu_records[1])
    if why := costrecord.same_protocol(*cpu_records):
        cpu_b = cpu_c = None
        cpu_problem_c = why
    for who, problem in ((base_m, cpu_problem_b), (cand_m, cpu_problem_c)):
        if problem:
            missing.append(f"cost cpu of {who}: {problem}")
    if cpu_b and cpu_c:
        check(
            "cost_cpu",
            cpu_c["p50"] <= 1.25 * cpu_b["p50"],
            cpu_b["p50"],
            cpu_c["p50"],
            "at most 1.25 x B0",
        )
    else:
        gr["cost_cpu"] = {
            "holds": None,
            "limit": "at most 1.25 x B0",
            "note": "not measured",
        }
    limit_ms, limit_problem = gpu_limit(_cost_record(BASELINE, "gpu"), gpu_records[1])
    if cost_c:
        if limit_problem:
            missing.append(f"cost gpu limit: {limit_problem}")
            gr["cost_gpu"] = {"holds": None, "limit": "at most 40 ms per frame, or B0's value (same protocol)",
                              "note": limit_problem}  # fmt: skip
        else:
            check("cost_gpu", cost_c["p50"] <= limit_ms, cost_b and cost_b["p50"], cost_c["p50"],
                  f"at most {limit_ms:.1f} ms per frame ({costrecord.protocol(gpu_records[1])})")  # fmt: skip
        if cost_c.get("vram_gb") is None:
            missing.append(f"VRAM of {cand_m}: not in its cost_gpu.json")
            gr["vram"] = {
                "holds": None,
                "limit": "at most 6 GB",
                "note": "not measured",
            }
        else:
            check(
                "vram",
                cost_c["vram_gb"] <= 6.0,
                cost_b and cost_b.get("vram_gb"),
                cost_c["vram_gb"],
                "at most 6 GB",
            )
    else:
        gr["cost_gpu"] = {
            "holds": None,
            "limit": "at most 40 ms per frame, or B0's value when B0 misses 40 ms (same protocol)",
            "note": "not measured",
        }
        gr["vram"] = {"holds": None, "limit": "at most 6 GB", "note": "not measured"}
        missing.append(f"VRAM of {cand_m}: no accepted cost_gpu.json")
    seeds, seeds_problem = seeds_status(_seeds_record(cand_m))
    if seeds:
        check(
            "seeds",
            seeds["spread"] <= SEED_SPREAD,
            None,
            seeds["spread"],
            f"AUC5 spread over 3 seeds at most {SEED_SPREAD}",
        )
    else:
        gr["seeds"] = {
            "holds": None,
            "limit": f"AUC5 spread over 3 seeds at most {SEED_SPREAD}",
            "note": seeds_problem,
        }
        missing.append(f"seeds of {cand_m}: {seeds_problem}")

    out["verdict"] = final_verdict(out["headline"], gr, missing)
    return out


SEED_SPREAD = 0.005
MAX_LOAD = (
    3.0  # background 1-minute load average above which a cost run is not accepted
)
QUALITY = ("A2_auc5", "A3_p90", "B1_acc@5_mean", "jitter_p95")


def final_verdict(headline: dict, guardrails: dict, missing: list[str]) -> dict:
    """METRICS.md's rule, three-valued: ``beats_baseline`` is True or False only when nothing is missing.

    A headline number or guardrail that is not measured (cost, VRAM, seeds,
    or a cost run taken on a loaded machine) makes the verdict
    ``"incomplete"`` and is listed in ``missing``. Guardrails that fail are
    listed whatever the verdict.
    """
    verdicts = {k: headline[k]["verdict"] for k in QUALITY}
    failed = sorted(k for k, g in guardrails.items() if g["holds"] is False)
    any_better = any(v == "improves" for v in verdicts.values())
    none_worse = not any(str(v).startswith("worse") for v in verdicts.values())
    cost = headline.get("cost_gpu_p50", {})
    cost_measured = "cand" in cost and "base" in cost
    if not cost_measured and not any(m.startswith("cost gpu") for m in missing):
        missing = [*missing, "cost gpu: not measured"]
    unmeasured = sorted(k for k, g in guardrails.items() if g["holds"] is None)
    result = {"guardrails_failed": failed, "guardrails_not_measured": unmeasured,
              "missing": sorted(set(missing))}  # fmt: skip
    if missing or unmeasured:
        return result | {"guardrails_hold": None if not failed else False, "rule_a": None,
                         "rule_b": None, "beats_baseline": "incomplete"}  # fmt: skip
    guard_ok = not failed
    cost_ok = cost["cand"] <= 1.25 * cost["base"]
    rule_a = guard_ok and any_better and none_worse and cost_ok
    rule_b = guard_ok and cost["verdict"] == "improves" and none_worse
    return result | {"guardrails_hold": guard_ok, "rule_a": rule_a, "rule_b": rule_b,
                     "beats_baseline": bool(rule_a or rule_b)}  # fmt: skip


BASELINE = "B0"
GPU_LIMIT_MS = 40.0  # METRICS.md's fixed gpu limit


def gpu_limit(b0: dict | None, cand: dict | None) -> tuple[float | None, str | None]:
    """The gpu cost limit for ``cand``: 40 ms, or B0's p50 when B0 misses 40 ms, from B0's record under ``cand``'s protocol.

    METRICS.md replaces a fixed limit B0 misses by "not worse than B0"
    (DECISIONS.md); the value is read from B0's record of the same thread
    protocol, so a gpu-v2 candidate waits for B0's gpu-v2 measurement.
    """
    summary, problem = costrecord.status(b0)
    if summary is None:
        return None, f"B0's gpu cost: {problem}"
    if cand is not None and costrecord.protocol(b0) != costrecord.protocol(cand):
        return None, (
            f"B0's gpu cost is {costrecord.protocol(b0)}, the candidate's {costrecord.protocol(cand)}: "
            f"measure B0 under {costrecord.protocol(cand)}"
        )
    return max(GPU_LIMIT_MS, summary["p50"]), None


def cost_status(record: dict | None) -> tuple[dict | None, str | None]:
    """``(summary, None)`` for an accepted cost run, ``(None, why)`` otherwise (``hbench.costrecord.status``)."""
    return costrecord.status(record)


def seeds_status(record: dict | None) -> tuple[dict | None, str | None]:
    if record is None:
        return None, "not measured (run seeds.py)"
    if len(record.get("auc5", {})) < 3:
        return None, "fewer than 3 seeds in seeds.json"
    return record, None


def _cost_record(method: str, device: str) -> dict | None:
    path = paths.TABLES / method / f"cost_{device}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _seeds_record(method: str) -> dict | None:
    path = paths.TABLES / method / "seeds.json"
    return json.loads(path.read_text()) if path.exists() else None


def markdown(result: dict) -> str:
    from hbench.report import fmt

    out = [f"# {result['candidate']} against {result['base']} ({', '.join(result['splits'])})", "",
           "## Headline (final)", "", "| Number | base | candidate | difference [95%] | min effect | verdict |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for key, h in result["headline"].items():
        if "diff" in h and isinstance(h["diff"], dict):
            base = (
                h["base"]["value"] if isinstance(h.get("base"), dict) else h.get("base")
            )
            cand = (
                h["cand"]["value"] if isinstance(h.get("cand"), dict) else h.get("cand")
            )
            d = h["diff"]
            out.append(
                f"| {key} {h.get('metric', '')} | {fmt(base)} | {fmt(cand)} | {fmt(d['value'])} [{fmt(d['low'])}, {fmt(d['high'])}] | {fmt(h['min_effect'])} | {h['verdict']} |"
            )
        else:
            out.append(
                f"| {key} | {fmt(h.get('base'))} | {fmt(h.get('cand'))} | | | {h['verdict']} |"
            )
    out += [
        "",
        "## Guardrails",
        "",
        "| Guardrail | base | candidate | limit | holds |",
        "|---|---|---|---|---|",
    ]
    for key, g in result["guardrails"].items():
        out.append(
            f"| {key} | {g.get('base')} | {g.get('cand')} | {g['limit']} | {g['holds']} |"
        )
    out += [
        "",
        "## Causal + the baseline's smoother (shared track), candidate - B0",
        "",
    ]
    for key, d in result.get("shared_smoother", {}).items():
        out.append(f"- {key}: {fmt(d['value'])} [{fmt(d['low'])}, {fmt(d['high'])}]")
    v = result["verdict"]
    out += ["", f"## Verdict: beats_baseline = {v['beats_baseline']}", ""]
    out += [
        f"- {k}: {v[k]}"
        for k in (
            "guardrails_hold",
            "rule_a",
            "rule_b",
            "guardrails_failed",
            "guardrails_not_measured",
        )
    ]
    if v["missing"]:
        out += [
            "",
            "Missing (the verdict stays incomplete until these are measured):",
            "",
        ]
        out += [f"- {m}" for m in v["missing"]]
    out.append("")
    return "\n".join(out)
