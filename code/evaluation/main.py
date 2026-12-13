import math, re, json
from collections import defaultdict
from evidence import DATA
from evaluation.audit import snapshot, policies


def check(r, o, trace, db):
    errors = []

    def require(ok, why):
        if not ok:
            errors.append(why)

    header = (DATA / "output.csv").read_text().strip().split(",")
    require(list(o) == header and o["case_id"] == r["case_id"], "contract")
    for k in header:
        if k.endswith("_json"):
            require(
                isinstance(o[k], list) and all(isinstance(z, dict) for z in o[k]), k
            )
    json.dumps(o, allow_nan=False)
    brief, rows = snapshot(r, db)
    require(trace["brief"] == brief.splitlines()[0], "campaign")
    valid = {r["case_id"], r["campaign_id"]}
    for ad in db.peer_ads(r["campaign_id"]):
        if ad["brand"].lower() in r["question"].lower() or "peer" in r["question"].lower():
            if ad["brand"].lower() in r["question"].lower():
                valid.add(ad["ad_id"])
    needed = set()
    pairs = defaultdict(list)
    arms = defaultdict(set)
    for x in rows:
        if x["eligible"] and x["ad_source"] == "campaign":
            pairs[x["scope_id"], x["ad_id"]].append(x)
        valid.update([x["delivery_id"], x["scope_id"], x["ad_id"]])
        needed.add(x["delivery_id"])
        for k in [
            "outcome_reports",
            "secondary_reports",
            "ab_tests",
            "video_segment_metrics",
        ]:
            for v in x[k]:
                require(v["reported_on"] <= r["as_of"], "future")
                valid.add(
                    v.get("report_id")
                    or v.get("segment_report_id")
                    or v.get("comparison_id")
                )
                if k == "ab_tests":
                    arms[v["comparison_id"]].add(v["arm_id"])
        if x["limit"]:
            valid.add(x["limit"]["limit_id"])
            needed.add(x["limit"]["limit_id"])
        for v in [x["outcome"], x["secondary"]]:
            if v:
                needed.add(v["report_id"])
        if "zero live-mode misroutes" in r["question"].lower():
            for sr in x["secondary_reports"]:
                if sr["metric"] == "live_mode_misrouting_rate":
                    needed.add(sr["report_id"])
                    break
    cited = {v["source_id"] for v in o["evidence_refs_json"]}
    require(needed <= cited <= valid, "evidence")
    # Evidence-to-claim provenance check: verify cited numeric values match SQLite records.
    report_index = {}
    for x in rows:
        for v in x["outcome_reports"]:
            report_index[v["report_id"]] = (x["delivery_id"], v["event"], v["count"])
        for v in x["secondary_reports"]:
            report_index[v["report_id"]] = (
                x["delivery_id"],
                v["metric"],
                (v["numerator"], v["denominator"]),
            )
    for ref in o["evidence_refs_json"]:
        sid = ref["source_id"]
        det = str(ref.get("detail", ""))
        if sid in report_index and sid.startswith("outcome-report_"):
            _, ev_name, actual_cnt = report_index[sid]
            if actual_cnt is not None and (m_cnt := re.search(rf"{re.escape(ev_name)}\s+(\d+)|(\d+)\s+outcomes", det)):
                claimed = int(m_cnt[1] or m_cnt[2])
                require(claimed == actual_cnt, "evidence claim mismatch")
        elif sid in report_index and sid.startswith("secondary-report_"):
            _, met_name, (act_u, act_v) = report_index[sid]
            if act_u is not None and (m_rat := re.search(r"(\d+)/(\d+)", det)):
                require(int(m_rat[1]) == act_u and int(m_rat[2]) == act_v, "evidence claim mismatch")

    def key(a):
        return a["scope"]["scope_id"], a["ad_variant_id"]

    ms = {key(m): m for m in o["decision_metrics_json"]}
    require(
        set(ms) == set(pairs) and len(ms) == len(o["decision_metrics_json"]),
        "metric coverage",
    )
    safe = set()
    for k, xs in pairs.items():
        if k not in ms:
            continue
        m = ms[k]
        x = xs[0]
        cost = round(sum(d["spend_usd"] for d in xs), 2)
        counts = [d["outcome"].get("count") for d in xs]
        n = sum(counts) if None not in counts else None
        require(
            m["qualifying_outcomes"] == n and m["spend_usd"] == cost, "reconciliation"
        )
        obj = r["objective"]
        expected = (
            cost / n
            if n and obj == "cost_per_outcome"
            else None
            if obj == "cost_per_outcome"
            else n
        )
        if obj == "net_value":
            q_norm = re.sub(r"\$(\d+),(\d+)", r"$\1\2", r["question"])
            match = re.search(
                r"Contribution is \$([\d.]+)", x["limit"].get("reason", "")
            ) or re.search(
                r"\$([\d.]+)(?:\s*/\s*unit|\s+per (?:qualifying )?unit)?\s+for\s+"
                + x["ad_id"]
                + r"\b",
                q_norm,
            )
            value = float(match[1] if match else r["outcome_value_usd"] or 0) - float(
                r["incentive_cost_usd"] or 0
            )
            expected = n * value - cost if n != None and value > 0 else None

        def same(a, b):
            return a == b or (a != None and b != None and abs(a - b) < 1e-6)

        require(
            m["primary"]["name"] == obj and same(m["primary"]["value"], expected),
            "primary",
        )
        secs = [d["secondary"] for d in xs]
        rate = None
        if (
            all(v.get("numerator") != None for v in secs)
            and len({v["window_days"] for v in secs}) == 1
        ):
            den = sum(v["denominator"] for v in secs)
            if den:
                rate = 100 * sum(v["numerator"] for v in secs) / den
        s = m["secondary"]
        for result, records, value in [
            (s, secs, rate),
            (m["primary"], [d["outcome"] for d in xs], expected),
        ]:
            state = (
                "pending"
                if any(z.get("settles_on") for z in records)
                else "unavailable"
                if value is None
                else "confirmed"
            )
            require(result["status"] == state, "snapshot status")
        bound = float(r["secondary_limit_pct"])
        require(
            s["name"] == r["secondary_metric"]
            and same(s["value"], rate)
            and s["limit"] == bound
            and s["operator"] == r["secondary_operator"],
            "secondary",
        )
        if (
            rate == None
            and "worst-case" in r["question"]
            and x["secondary"].get("denominator")
        ):
            audit = re.search(
                r"(\d+) misroutes? (?:among|out of|in) (?:the )?(\d+)", r["question"]
            )
            v_den = x["secondary"]["denominator"]
            high = int(audit[1]) + v_den - int(audit[2])
            rate = 100 * high / v_den
        ok = (
            None
            if rate == None
            else rate <= bound
            if r["secondary_operator"] == "<="
            else rate >= bound
        )
        require(s["meets_limit"] == ok, "limit")
        extra_ok = True
        if "zero live-mode misroutes" in r["question"].lower():
            extra_secs = [
                next(
                    (z for z in d["secondary_reports"] if z["metric"] == "live_mode_misrouting_rate"),
                    {},
                )
                for d in xs
            ]
            extra_ok = (
                bool(extra_secs)
                and all(not z.get("settles_on") for z in extra_secs)
                and all(z.get("numerator") == 0 and z.get("denominator") for z in extra_secs)
            )
        if (
            ok
            and extra_ok
            and n
            and expected != None
            and expected > 0
            and x["eligible"]
            and x["ad_source"] == "campaign"
        ):
            minimum = re.search(r"at least (\d+) confirmed outcomes", r["question"])
            if not minimum or n >= int(minimum[1]):
                safe.add(k)
    spent = defaultdict(float)
    seen = set()
    for a in o["allocations_json"]:
        k = key(a)
        v = a["allocation_usd"]
        require(
            k in safe and k not in seen and v > 0 and round(v, 2) == v, "authorization"
        )
        if k not in pairs or k not in ms:
            continue
        seen.add(k)
        spent[k[0]] += v
        x = pairs[k][0]
        l = x["limit"]
        cap = l.get("max_spend_usd")
        require(cap == None or v <= cap, "ad cap")
        require(
            x["max_spend_usd"] == None or spent[k[0]] <= x["max_spend_usd"] + 1e-8,
            "scope cap",
        )
        if l.get("remaining_capacity") != None:
            require(
                v * ms[k]["qualifying_outcomes"]
                <= l["remaining_capacity"] * ms[k]["spend_usd"] + 1e-7,
                "capacity",
            )
        if "full-budget" in r["question"] or "complete block" in r["question"]:
            require(v == cap and len(o["allocations_json"]) == 1, "block")
            count = math.floor(
                v * ms[k]["qualifying_outcomes"] / ms[k]["spend_usd"] + 1e-9
            )
            require(ms[k]["projection"]["outcomes"] == count, "forecast")
            if r["objective"] == "net_value":
                require(count * ms[k]["unit_contribution_usd"] > v, "projected loss")
        require(
            trace["inspections"].get(x["delivery_id"], [None] * 3)[2] != False,
            "creative approval",
        )
    left = o["unallocated_budget_usd"]
    require(
        left >= 0 and abs(sum(spent.values()) + left - float(r["budget_usd"])) < 1e-7,
        "budget",
    )
    policies(r, o, rows, require)
    if "fixed booking options" in r["question"]:
        chosen = [ms[k]["projection"] for k in seen]
        require(
            len(chosen) > 0 and len({v.get("option") for v in chosen}) == 1, "overlap"
        )
        require(
            sum(v.get("uninstalls", 0) for v in chosen) * 100
            <= float(r["secondary_limit_pct"])
            * sum(v.get("installs", 0) for v in chosen),
            "portfolio guard",
        )
        limit = re.search(r"(\d+)% uninstall cap in every", r["question"])
        if limit:
            require(
                all(
                    v.get("uninstalls", 0) * 100 <= int(limit[1]) * v.get("installs", 0)
                    for v in chosen
                ),
                "local guard",
            )
        for a in o["allocations_json"]:
            require(
                a["allocation_usd"] == ms[key(a)]["projection"]["spend_usd"], "prorated"
            )
    if "day zero" in " ".join(x["limit"].get("reason", "") for x in rows):
        require(
            any("fits_deadline" in v for v in o["comparisons_json"]), "missing timing"
        )
    tested = set()
    for c in o["comparisons_json"]:
        require(
            all(
                isinstance(c[k], list) and all(isinstance(v, str) for v in c[k])
                for k in ["arms", "varied", "held_fixed"]
            ),
            "comparison format",
        )
        if c["status"] == "analyzed":
            cid = c["comparison_id"]
            tested.add(cid)
            require(
                cid in arms
                and set(c["arms"]) == arms[cid]
                and all(v in c["finding"] for v in c["arms"]),
                "arm evidence",
            )
        else:
            require(
                c["comparison_id"] == None
                and r["secondary_metric"] in c["decision_rule"],
                "test rule",
            )
            if "estimated_cost_usd" in c:
                require(
                    c["available_for_test_usd"] == left
                    and c["fits_budget"] == (left >= c["estimated_cost_usd"]),
                    "trial budget",
                )
                if "per_arm_usd" in c:
                    require(
                        c["estimated_cost_usd"]
                        == 2 * c["per_arm_usd"] + c["setup_usd"],
                        "trial cost",
                    )
                if "result_date" in c:
                    import datetime

                    due = datetime.datetime.strptime(
                        r["as_of"][:4]
                        + " "
                        + re.search("(January|February|December) [0-9]+", r["question"])[
                            0
                        ],
                        "%Y %B %d",
                    )
                    require(
                        c["fits_deadline"]
                        == (c["result_date"][5:] <= due.strftime("%m-%d")),
                        "timing",
                    )
    require(tested == {k for k, v in arms.items() if len(v) >= 2}, "completed tests")
    for a in o["creative_recommendations_json"]:
        require(
            (a["ad_variant_id"] is None or a["ad_variant_id"] in valid)
            and bool(a.get("reference"))
            and bool(a.get("element"))
            and bool(a.get("proposed_change")),
            "creative source",
        )
        ts = re.search(r"(\d+)–(\d+)\s*ms", str(a.get("reference", "")))
        if ts and a["ad_variant_id"]:
            s_ms, e_ms = int(ts[1]), int(ts[2])
            ad_segs = [
                v
                for x in rows
                if x["ad_id"] == a["ad_variant_id"]
                for v in x["video_segment_metrics"]
            ]
            if ad_segs:
                max_end = max(v["segment_end_ms"] for v in ad_segs)
                min_start = min(v["segment_start_ms"] for v in ad_segs)
                require(s_ms >= min_start and e_ms <= max_end, "creative timestamp")
    require(bool(str(o.get("rationale", "")).strip()), "rationale")
    return sorted(set(errors))


ERROR_CATEGORIES = {
    "contract": "structural_validity",
    "allocations_json": "structural_validity",
    "decision_metrics_json": "structural_validity",
    "creative_recommendations_json": "structural_validity",
    "comparisons_json": "structural_validity",
    "evidence_refs_json": "structural_validity",
    "comparison format": "structural_validity",
    "reconciliation": "mathematical_correctness",
    "primary": "mathematical_correctness",
    "secondary": "mathematical_correctness",
    "budget": "mathematical_correctness",
    "ad cap": "mathematical_correctness",
    "scope cap": "mathematical_correctness",
    "combined cap": "mathematical_correctness",
    "capacity": "mathematical_correctness",
    "projected loss": "mathematical_correctness",
    "portfolio guard": "mathematical_correctness",
    "local guard": "mathematical_correctness",
    "prorated": "mathematical_correctness",
    "evidence": "evidence_correctness",
    "evidence claim mismatch": "evidence_correctness",
    "future": "evidence_correctness",
    "campaign": "evidence_correctness",
    "snapshot status": "evidence_correctness",
    "metric coverage": "semantic_completeness",
    "completed tests": "semantic_completeness",
    "missing delivery": "semantic_completeness",
    "arm evidence": "semantic_completeness",
    "unisolated change": "semantic_completeness",
    "rationale": "semantic_completeness",
    "creative source": "creative_grounding",
    "creative approval": "creative_grounding",
    "creative timestamp": "creative_grounding",
    "segment grounding": "creative_grounding",
    "authorization": "decision_feasibility",
    "limit": "decision_feasibility",
    "block": "decision_feasibility",
    "forecast": "decision_feasibility",
    "overlap": "decision_feasibility",
    "signed terms": "decision_feasibility",
    "signed bundle": "decision_feasibility",
    "signed counts": "decision_feasibility",
    "quoted cost": "decision_feasibility",
    "trial budget": "decision_feasibility",
    "trial cost": "decision_feasibility",
    "missing timing": "decision_feasibility",
    "timing": "decision_feasibility",
    "test rule": "decision_feasibility",
    "test design": "decision_feasibility",
}


def categorize_errors(errors):
    cats = {
        "structural_validity": [],
        "mathematical_correctness": [],
        "evidence_correctness": [],
        "semantic_completeness": [],
        "creative_grounding": [],
        "decision_feasibility": [],
    }
    for e in errors:
        cats[ERROR_CATEGORIES.get(e, "decision_feasibility")].append(e)
    return cats
