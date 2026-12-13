"""Bounded independent challenger agent to attempt disproving a proposed campaign plan."""

from collections import defaultdict
from decimal import Decimal as D
import re

from evaluation.audit import snapshot
from evidence import DATA


def challenge_plan(r, result, trace, verifier_db):
    """Independently challenge a proposed plan against raw SQLite evidence."""
    findings = []
    recompute = False
    q = r["question"]
    cut = r["as_of"]
    _, rows = snapshot(r, verifier_db)

    by_key = defaultdict(list)
    for x in rows:
        if x["eligible"] and x["ad_source"] == "campaign":
            by_key[(x["scope_id"], x["ad_id"])].append(x)

    # 1. Future leakage & missed-report check against independent snapshot
    reported_metrics = {
        (m["scope"]["scope_id"], m["ad_variant_id"]): m
        for m in result["decision_metrics_json"]
    }
    if set(reported_metrics) != set(by_key):
        findings.append("eligible scope/ad coverage mismatch against independent SQL")
        recompute = True

    for k, xs in by_key.items():
        if k not in reported_metrics:
            continue
        m = reported_metrics[k]
        for d in xs:
            if d["delivery_date"] > cut:
                findings.append(f"future delivery {d['delivery_id']}")
            for tbl in ["outcome_reports", "secondary_reports", "ab_tests", "video_segment_metrics"]:
                if any(v["reported_on"] > cut for v in d[tbl]):
                    findings.append(f"future record in {tbl} for {d['delivery_id']}")
        counts = [d["outcome"].get("count") for d in xs]
        exp_n = sum(counts) if None not in counts else None
        if m["qualifying_outcomes"] != exp_n:
            findings.append(f"missed/mismatched outcome report for {k}")
            recompute = True
        secs = [d["secondary"] for d in xs]
        if all(v.get("numerator") is not None for v in secs) and len({v["window_days"] for v in secs}) == 1:
            den = sum(v["denominator"] for v in secs)
            if den and m["secondary"]["value"] is not None:
                exp_rate = 100.0 * sum(v["numerator"] for v in secs) / den
                if abs(exp_rate - m["secondary"]["value"]) > 1e-4:
                    findings.append(f"secondary rate mismatch for {k}")
                    recompute = True

    # 2. Better feasible allocation / dominance check (for divisible allocations without shared caps)
    allocs = result["allocations_json"]
    spent = {(a["scope"]["scope_id"], a["ad_variant_id"]): D(str(a["allocation_usd"])) for a in allocs}
    budget = D(r["budget_usd"])
    is_block = "complete block" in q.lower() or "full-budget" in q.lower()
    is_pkg = "fixed booking options" in q.lower()
    if not is_block and not is_pkg and "shared" not in q.lower():
        # Check if any unallocated cleared, passing ad has strictly higher yield per dollar than a funded ad
        funded_yields = []
        unfunded_yields = []
        for k, m in reported_metrics.items():
            xs = by_key[k]
            x = xs[0]
            if trace.get("inspections", {}).get(x["delivery_id"], [None] * 3)[2] is False:
                continue
            n = m["qualifying_outcomes"]
            cost = m["spend_usd"]
            if not n or not cost or not m["secondary"]["meets_limit"]:
                continue
            if "extra_secondary_check" in m and not m["extra_secondary_check"]["meets_limit"]:
                continue
            y = (n / cost) * (m.get("unit_contribution_usd") or 0) - 1 if r["objective"] == "net_value" else (n / cost)
            if y <= 0:
                continue
            l = x["limit"]
            cap = D(str(l["max_spend_usd"])) if l.get("max_spend_usd") is not None else budget
            if l.get("remaining_capacity") is not None:
                cap = min(cap, D(str(l["remaining_capacity"])) * D(str(cost)) / D(str(n)))
            scope_cap = D(str(x["max_spend_usd"])) if x["max_spend_usd"] is not None else budget
            max_k = min(cap, scope_cap, budget)
            cur = spent.get(k, D("0"))
            if cur > 0:
                funded_yields.append((y, k, cur, max_k))
            elif max_k >= D("0.01"):
                unfunded_yields.append((y, k, max_k))
        if funded_yields and unfunded_yields:
            min_f_y, min_f_k, _, _ = min(funded_yields)
            max_u_y, max_u_k, _ = max(unfunded_yields)
            if max_u_y > min_f_y + 1e-6 and D(str(result["unallocated_budget_usd"])) == 0:
                findings.append(f"potential dominating swap: {max_u_k} ({max_u_y:.4f}) > {min_f_k} ({min_f_y:.4f})")
                recompute = True

    # 3. Creative timestamp grounding check
    for cr in result["creative_recommendations_json"]:
        ref = cr.get("reference", "")
        ts = re.search(r"(\d+)–(\d+)\s*ms", ref)
        if ts and cr.get("ad_variant_id"):
            s_ms, e_ms = int(ts[1]), int(ts[2])
            segs = [
                v
                for x in rows
                if x["ad_id"] == cr["ad_variant_id"]
                for v in x["video_segment_metrics"]
            ]
            if segs and cr.get("element") == "opening shot":
                if not any(v["segment_start_ms"] == s_ms and v["segment_end_ms"] == e_ms for v in segs):
                    findings.append(f"segment timestamp {s_ms}-{e_ms} ms not found in video_segment_metrics")

    # 4. Fixed booking split check
    if is_pkg and allocs:
        if any(a["allocation_usd"] != reported_metrics[(a["scope"]["scope_id"], a["ad_variant_id"])]["projection"]["spend_usd"] for a in allocs):
            findings.append("fixed booking option appears prorated")
            recompute = True

    # 5. Comparison causality check
    for c in result["comparisons_json"]:
        if c["status"] == "analyzed" and len(c["varied"]) > 1:
            if "complete packages" not in c["finding"].lower() and "contamination" not in c["finding"].lower():
                findings.append(f"multivariate comparison {c['comparison_id']} missing package caveat")

    return dict(
        verdict="CHALLENGED" if findings else "PASS",
        findings=findings,
        recompute_recommended=recompute,
    )
