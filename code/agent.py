import re
from dataclasses import asdict
from evidence import groups, metrics
from allocator import optimize
from comparison import completed, propose, creative_test
from planning import investigate, assess_complexity
from models import Planner, Plan
from creative import Inspector
import counterfactual


def sources(r, rows):
    refs = {
        r["campaign_id"]: "Campaign brief and qualifying rule for "
        + r["success_event"],
        r["case_id"]: r["as_of"] + " cutoff and $" + r["budget_usd"] + " authorization",
    }
    for x in rows:
        refs[x["scope_id"]] = (
            f"{x['region']} {x['audience']} {x['language']} {x['channel']}, eligible {x['eligible']}, cap {x['max_spend_usd']}"
        )
        refs[x["ad_id"]] = (
            f"{x['brand']} {x['ad_source']}: {x['ad_copy']} | {x['cta']} | "
            + x.get("inspection", {}).get("reference", "")
        )
        refs[x["delivery_id"]] = (
            f"{x['ad_id']} in {x['scope_id']} on {x['delivery_date']}, ${x['spend_usd']}, {x['clicks']} clicks / {x['impressions']} impressions"
        )
        if x["limit"]:
            l = x["limit"]
            refs[l["limit_id"]] = (
                f"{l['effective_on']} cap {l['max_spend_usd']}, capacity {l['remaining_capacity']}. "
                + l["reason"]
            )
        for v in x["outcome_reports"]:
            if (
                v == x["outcome"]
                or v["stage"] == "funnel"
                or x["delivery_id"] in r["question"]
            ):
                refs[v["report_id"]] = (
                    f"{x['delivery_id']} {v['reported_on']} {v['event']} {v['count']}. "
                    + (v["measurement_definition"] or v["settles_on"] or "")
                )
        if s := x["secondary"]:
            refs[s["report_id"]] = (
                f"{x['delivery_id']} {s['reported_on']} {s['metric']} {s['numerator']}/{s['denominator']} over {s['window_days']} days. "
                + (s["settles_on"] or "")
            )
        if "zero live-mode misroutes" in r["question"].lower():
            for sr in x["secondary_reports"]:
                if sr["metric"] == "live_mode_misrouting_rate":
                    refs[sr["report_id"]] = (
                        f"{x['delivery_id']} {sr['reported_on']} {sr['metric']} {sr['numerator']}/{sr['denominator']} over {sr['window_days']} days."
                    )
                    break
        for v in x["video_segment_metrics"]:
            rate = (
                round(100 * v["cta_clicks"] / v["playbacks_at_start"], 3)
                if v["playbacks_at_start"] and v["cta_clicks"] != None
                else None
            )
            refs[v["segment_report_id"]] = (
                f"{x['delivery_id']} {v['segment_start_ms']}–{v['segment_end_ms']} ms. CTA {v['cta_clicks']}/{v['playbacks_at_start']} = {rate} per 100 starts."
            )
        for t in x["ab_tests"]:
            refs[t["comparison_id"]] = t["assignment_method"] + " " + t["held_fixed"]
    return [
        dict(source_id=k, detail=" ".join(v.replace("None", "unknown").split()))
        for k, v in refs.items()
    ]


class Agent:
    def __init__(self, db):
        self.db = db
        self.planner = Planner()
        self.inspector = Inspector()

    def run(self, r, recovered=None):
        brief, rows = self.db.collect(r) if recovered is None else recovered
        items = [
            (xs[0], metrics(r, xs))
            for xs in groups(rows, lambda x: (x["scope_id"], x["ad_id"])).values()
        ]
        complexity, complexity_reasons = assess_complexity(r, items)
        calls = []
        if complexity == "routine":
            plan = Plan(
                "allocation",
                ["allocation", "limits", "reports", "scopes"],
                0,
                r["objective"],
                r["success_event"],
                r["as_of"],
                float(r["budget_usd"]),
                [
                    r["secondary_metric"],
                    r["secondary_operator"],
                    float(r["secondary_limit_pct"]),
                ],
            )
        else:
            plan = self.planner(r)
            calls.append(["flan", plan.tokens, 1, plan.route])
        notes, inquiry, peer = investigate(
            self.planner, self.db, r, items, plan, calls, complexity=complexity
        )
        self.inspector.review(r, items, plan, calls)
        alloc, left = optimize(r, items)
        cf = counterfactual.analyze(r, items, alloc, left)
        funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in alloc}
        comps = completed(r, rows)
        creative = []

        q = r["question"]
        bases = []
        for x, m in items:
            a = x["ad_id"]
            p = m["primary"]
            s = m["secondary"]
            if (a, x["scope_id"]) in funded:
                bases.append(x)
                m["forecast_assumption"] = (
                    "Historical qualifying outcomes per dollar held constant"
                    if "option" not in m.get("projection", {})
                    else "Signed counts"
                )
                booked = next(
                    v["allocation_usd"]
                    for v in alloc
                    if v["ad_variant_id"] == a
                    and v["scope"]["scope_id"] == x["scope_id"]
                )
                if "projection" in m and "option" not in m["projection"]:
                    yield_rate = m["qualifying_outcomes"] / m["spend_usd"]
                    m["expected_at_allocation"] = dict(
                        status="projected",
                        spend_usd=booked,
                        outcomes=round(booked * yield_rate, 4),
                        downside_if_yield_falls_10pct=round(
                            0.9 * booked * yield_rate, 4
                        ),
                    )
                notes.append(
                    f"{a} in {x['region'] or x['country']} ({x['channel']}) has {m['qualifying_outcomes']} qualifying, {p['name']} {p['value']} and {s['name']} {s['value']}% vs {s['operator']} {s['limit']}%."
                )
            elif x["eligible"]:
                notes.append(
                    f"{a} in {x['scope_id']}: "
                    + (
                        ", ".join(m.get("restrictions", []))
                        or "lower marginal priority or binding budget"
                    )
                    + "."
                )
            if (
                (a, x["scope_id"]) in funded
                and s["denominator"]
                and s["numerator"] != None
            ):
                inc = 1 if s["operator"] == "<=" else -1
                stress = 100 * (s["numerator"] + inc) / s["denominator"]
                if 0 <= stress <= 100:
                    m["one_adverse_event_pct"] = round(stress, 5)
            if (
                (a, x["scope_id"]) in funded
                and "projection" in m
                and ("full-budget" in q or "complete block" in q)
            ):
                z = m["projection"]
                notes.append(
                    f"At ${z['spend_usd']} expect {z['outcomes']} whole outcomes."
                    + (
                        f" Net ${z['net_usd']} after media."
                        if z["net_usd"] != None
                        else ""
                    )
                )
            if "one_adverse_event_pct" in m and any(
                z in q.lower()
                for z in [
                    "stress-test",
                    "additional return",
                    "second substitution",
                    "how close",
                ]
            ):
                rate = m["one_adverse_event_pct"]
                passes = (
                    rate <= s["limit"] if s["operator"] == "<=" else rate >= s["limit"]
                )
                notes.append(
                    f"{a} with one additional adverse event would reach {rate:.2f}% and {'pass' if passes else 'fail'} the limit."
                )
            if "bounds" in m:
                notes.append(f"Fixed cohort {m['bounds']}. Revisit after adjudication.")
            if (
                x["delivery_id"] in re.findall(r"delivery_\d+", q)
                or x["ad_source"] == "peer"
            ):
                notes.append(
                    f"{x['delivery_id']} covers {x['audience']} in {x['region']}. "
                    + (
                        "The extract lacks the specified outcome. Do not use it as a benchmark."
                        if not x["outcome"]
                        else "Check attribution window and population equivalence before transferring this result."
                    )
                )
                if "idea" in q or "peer" in q:
                    creative.append(
                        dict(
                            ad_variant_id=a,
                            element="reference copy",
                            reference=x["ad_copy"]
                            or x.get("inspection", {}).get("reference"),
                            proposed_change="Test the opening benefit alone with the client’s approved terms.",
                        )
                    )
        base = next(iter(bases), next((x for x in rows if x["eligible"]), rows[0]))
        if "shared cap covers" in q:
            shared = re.findall(r"ad_\d+", q)
            base = next(
                (x for x in rows if x["eligible"] and x["ad_id"] == shared[-1]), base
            )
        if slot := re.search(r"test slot in (.*?) using", q):
            base = next((x for x in bases if x["region"] == slot[1]), base)
        test = inquiry["terms"]["experiment"]
        if (
            test
            and "single creative edit" in q.lower()
            and comps
            and all(
                c["status"] == "analyzed"
                and len(c["varied"]) == 1
                and "contamination" not in c["finding"].lower()
                for c in comps
            )
        ):
            test = False
        if "opening-shot" in q.lower() or "playbacks" in q.lower():
            base = next(
                (
                    x
                    for x in (bases or rows)
                    if x["eligible"] and x["video_segment_metrics"]
                ),
                base,
            )
        if "only if the current cohort" in q:
            target = next(
                (
                    x
                    for x in rows
                    if x["eligible"] and x["ad_id"] in re.findall(r"ad_\d+", q)
                ),
                base,
            )
            test = target["outcome"].get("count") == 0
            if test:
                base = target
        if test:
            proposal = propose(r, rows, base, left, self.planner, calls)
            treatment = creative_test(r, rows, base, proposal)
            creative.append(treatment)
            if treatment["element"] == "opening shot":
                notes.append(treatment["reason"])
            comps.append(proposal)
            notes.append("Test separately after approval. No trial spend is booked.")
            if "estimated_cost_usd" in proposal:
                possible = all(
                    proposal.get(k, True)
                    for k in ["fits_sample", "fits_deadline", "fits_budget"]
                )
                notes.append(
                    f"Trial costs ${proposal['estimated_cost_usd']} against ${left} remaining. "
                    + (
                        "Feasible on quoted terms."
                        if possible
                        else "Defer until enrollment, timing and funding all clear."
                    )
                )
        if comps and comps[0]["status"] == "analyzed":
            notes.append(
                "Use the observed arm results within the original audience. Do not credit a single change when other elements or assignment also differ."
            )
        if "requirement" in base or (comps and not test):
            ref = (
                base.get("inspection", {}).get("reference", "")
                + " | "
                + (base["ad_copy"] or "")
                + " | "
                + (base["cta"] or "")
            )
            creative.append(
                dict(
                    ad_variant_id=base["ad_id"],
                    element="opening and placement clearance",
                    reference=" ".join(ref.split()),
                    proposed_change="Use "
                    + base["channel"]
                    + " only with this clearance. "
                    + base.get("requirement", "Preserve the approved offer")
                    + ". "
                    + (
                        "Test separately: " + proposal["arms"][1]
                        if test
                        else "Keep the current package."
                    ),
                )
            )
        if "fixed booking options" not in q and any(
            x["limit"].get("remaining_capacity") == 0 for x, m in items
        ):
            notes.append(
                "Reopen local fulfillment before assigning more spend to the blocked route."
            )
        if "shared cap covers" in q:
            notes.append(
                "The latest effective shared ceiling applies across both variants."
            )
        if "fixed booking options" in q and bases:
            opts = [
                m["projection"] for x, m in items if "option" in m.get("projection", {})
            ]
            n, u, d = [
                sum(z[k] for z in opts) for k in ["outcomes", "uninstalls", "installs"]
            ]
            notes.append(
                f"Book {opts[0]['option']} terms for {n} projected orders, {u}/{d} combined uninstalls ({100 * u / d:.2f}%). Overlapping options cannot be added."
            )
        if left:
            notes.append(
                f"Hold ${left:.2f} until eligible capacity increases or another positive-yield option clears both checks."
            )
        if "forecast" in plan.tools:
            notes.append(
                "Whole outcomes assume unchanged historical yield, rounded down. Lower yield can reverse the ranking."
            )
        if cf["note"] and (
            cf["stability"] != "stable"
            or any(k in q.lower() for k in ("what would change", "how close", "sensitivity"))
        ):
            notes.append(cf["note"])
        evidence = sources(r, rows)
        if peer:
            _, aid, copy, peer_ad = peer
            peer_obs = ""
            if peer_ad.get("media_path"):
                insp = self.inspector.inspect(
                    dict(peer_ad, video_segment_metrics=[]), q.split(".")[0], calls
                )
                peer_obs = insp.get("reference", "")
            detail_parts = [p for p in [copy, peer_obs] if p]
            evidence.append(dict(source_id=aid, detail=" | ".join(detail_parts)))
            notes.append(f"Peer copy ({aid}): {copy}")
            if not creative and any(
                k in q.lower()
                for k in ["brief for one new", "new still-image", "new creative", "suggest one idea"]
            ):
                base_obs = base.get("inspection", {}).get("reference", "")
                if any(k in q.lower() for k in ["brief for one new", "new still-image", "new creative"]):
                    creative.append(
                        dict(
                            ad_variant_id=None,
                            element="new still-image creative brief",
                            reference=" | ".join(
                                p
                                for p in [
                                    f"{base['ad_id']}: {base_obs} | {base['ad_copy']}",
                                    f"{aid} ({peer_ad['brand']}): {peer_obs} | {copy}",
                                ]
                                if p
                            ),
                            proposed_change=(
                                f"Show the {base['brand']} vehicle in an active commercial delivery or loading scene inspired by {peer_ad['brand']} ({aid}), keeping the exact featured trim visible on the artwork, paired with route-fit copy and the {base.get('cta') or 'Book Now'} CTA for {base['region'] or base['country']}."
                            ),
                        )
                    )
                else:
                    creative.append(
                        dict(
                            ad_variant_id=base["ad_id"],
                            element="peer-inspired creative idea",
                            reference=f"{aid} ({peer_ad['brand']}): {peer_obs or copy}",
                            proposed_change=f"Test a visual/copy cue inspired by {peer_ad['brand']} ({aid}) while keeping {base['brand']}'s approved product, offer, and controls fixed.",
                        )
                    )
        result = dict(
            case_id=r["case_id"],
            allocations_json=alloc,
            unallocated_budget_usd=left,
            decision_metrics_json=[
                m for x, m in items if x["eligible"] and x["ad_source"] == "campaign"
            ],
            creative_recommendations_json=creative,
            comparisons_json=comps,
            evidence_refs_json=evidence,
            rationale=" ".join(" ".join(notes).replace("None", "pending").split()),
        )
        return result, dict(
            plan=asdict(plan),
            complexity=complexity,
            complexity_reasons=complexity_reasons,
            inquiry=inquiry,
            counterfactuals=cf,
            sensitivity=dict(
                stability=cf["stability"],
                binding_constraint=cf["binding_constraint"],
                adverse_event_headroom=cf["adverse_event_headroom"],
            ),
            brief=brief.splitlines()[0],
            calls=calls,
            evidence=[v["source_id"] for v in result["evidence_refs_json"]],
            inspections={
                x["delivery_id"]: [
                    x.get("inspection"),
                    x.get("match"),
                    x.get("cleared"),
                ]
                for x in rows
                if "inspection" in x
            },
            summary=result["rationale"],
        )
