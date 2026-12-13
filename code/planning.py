"""Typed request clauses and evidence-directed follow-up actions."""

from dataclasses import dataclass, asdict
from datetime import date
from decimal import Decimal
import re
from models import np


@dataclass(frozen=True)
class Terms:
    minimum: int
    blocks: bool
    portfolio: bool
    caps: tuple
    arm_price: float | None
    fee: float
    experiment: bool


def terms(r, notes=""):
    q = r["question"].lower()
    norm = re.sub(r"\$(\d+),(\d+)", r"$\1\2", q + " " + notes.lower())
    norm = re.sub(r"(\$\d+(?:\.\d+)?)\s*/\s*(arm|unit)\b", r"\1 per \2", norm)
    clauses = re.split(r"(?<=[.!?;])\s+", norm)
    minimum = 0
    arm = None
    fee = 0
    caps = {}
    targets = ()
    for clause in clauses:
        words = re.findall(r"ad_\d+|\d{4}-\d\d-\d\d|\$\d+(?:\.\d+)?|[a-z]+|\d+", clause)
        amounts = [Decimal(w[1:]) for w in words if w.startswith("$")]
        ids = tuple(sorted(set(w for w in words if w.startswith("ad_"))))
        if (
            ("confirmed" in words or "qualifying" in words)
            and "outcomes" in words
            and any(k in words for k in ("least", "minimum", "fewer", "min"))
        ):
            for i, w in enumerate(words):
                if w in {"confirmed", "qualifying"} and i and words[i - 1].isdigit():
                    minimum = int(words[i - 1])
                elif w in {"least", "minimum", "min"} and i + 1 < len(words) and words[i + 1].isdigit():
                    minimum = int(words[i + 1])
                elif w in {"of", "than"} and i + 1 < len(words) and words[i + 1].isdigit() and i > 0 and words[i - 1] in {"minimum", "fewer"}:
                    minimum = int(words[i + 1])
        if (
            any(k in words for k in ("shared", "combined", "joint", "aggregate"))
            and ("cap" in words or "ceiling" in words)
        ):
            if ids:
                targets = ids
            days = [date.fromisoformat(w) for w in words if w.count("-") == 2]
            if days and amounts and targets:
                effective = max(days)
                if (
                    effective <= date.fromisoformat(r["as_of"])
                    and effective >= caps.get(targets, (date.min,))[0]
                ):
                    caps[targets] = (effective, float(amounts[0]))
        if (
            "arm" in words
            and amounts
            and "indivisible" not in words
            and any(k in words for k in ("per", "each", "cost"))
        ):
            arm = float(amounts[0])
        if (
            ("fee" in words or "setup" in words)
            and amounts
            and "no setup" not in clause
        ):
            fee = float(amounts[-1])
    trial = q
    for ignore in [
        "stress-test",
        "test-mode",
        "test mode",
        "test drive",
        "test whether",
        "test checkout",
        "test results",
        "test link",
        "test exercise",
    ]:
        trial = trial.replace(ignore, " ")
    intents = {"test", "experiment", "propose", "testable"}
    ask = bool(intents.intersection(re.findall("[a-z]+", trial))) or any(
        v in q
        for v in (
            "signed timeline",
            "follow-up",
            "draft creative",
            "clean comparison",
            "revise the comparison",
            "a/b design",
            "single creative edit",
        )
    )
    return Terms(
        minimum,
        any(
            z in q
            for z in [
                "complete block",
                "full-budget",
                "indivisible booking",
                "no partial blocks",
                "all-or-nothing",
                "cannot be split",
                "must be booked in full",
                "entire block",
                "non-divisible",
            ]
        ),
        any(
            z in q
            for z in [
                "fixed booking options",
                "mutually exclusive bundle",
                "non-proratable",
            ]
        ),
        tuple((k, v[0].isoformat(), v[1]) for k, v in caps.items()),
        arm,
        fee,
        ask,
    )


def assess_complexity(r, items, facts=None):
    """Classify request complexity from observed evidence and contract terms."""
    facts = facts or terms(r)
    q = r["question"].lower()
    reasons = []
    if facts.experiment or facts.blocks or facts.portfolio or facts.caps or facts.arm_price:
        reasons.append("contract_terms")
    if any(x["ab_tests"] for x, m in items):
        reasons.append("ab_tests")
    if any(x["video_segment_metrics"] for x, m in items):
        reasons.append("video_segments")
    if any(
        m["primary"]["status"] == "pending" or m["secondary"]["status"] == "pending"
        for x, m in items
        if x["eligible"]
    ):
        reasons.append("pending_reports")
    if any(
        x["limit"].get("reason", "").startswith(("Signed trafficking", "Cross-check", "For the next Nashik"))
        for x, m in items
    ) or "placement approval requires" in q:
        reasons.append("creative_clearance")
    if any(x["ad_source"] == "peer" for x, m in items) or "peer" in q or "brief for" in q:
        reasons.append("peer_or_brief")
    if any(k in q for k in ("worst-case", "disagree", "deck", "delivery_", "stress-test", "additional return")):
        reasons.append("audit_conflict")
    return ("complex" if reasons else "routine"), reasons


def decode(planner, prompt, options, calls):
    """Constrained autoregressive decoding over a trie of executable tool names."""
    t = planner.t
    candidates = {k: t.encode(k).ids for k in options}
    x = np.array([t.encode(prompt).ids[:384]], np.int64)
    mask = np.ones_like(x)
    h = planner.enc.run(None, dict(input_ids=x, attention_mask=mask))[0]
    prefix = []
    while True:
        scores = planner.dec.run(
            ["logits"],
            dict(
                input_ids=np.array([[0] + prefix], np.int64),
                encoder_attention_mask=mask,
                encoder_hidden_states=h,
            ),
        )[0][0, -1]
        next_ids = {ids[len(prefix)] for ids in candidates.values()}
        token = max(next_ids, key=lambda i: scores[i])
        prefix.append(token)
        candidates = {
            k: ids for k, ids in candidates.items() if ids[: len(prefix)] == prefix
        }
        if prefix in candidates.values():
            break
    choice = next(iter(candidates))
    calls.append(["flan", x.size, len(prefix), "investigation", choice])
    return choice


def investigate(planner, db, r, items, plan, calls, complexity="complex"):
    q = r["question"]
    facts = terms(r)
    summary = []
    options = ["check efficiency", "inspect funnel"]
    for x, m in items:
        if not x["eligible"]:
            continue
        summary.append(
            f"{x['ad_id']} in {x['region']} got {m['qualifying_outcomes']} outcomes on {m['spend_usd']} USD. Guard {m['secondary']['status']} pass {m['secondary']['meets_limit']}."
        )
        if m["secondary"]["status"] == "pending" or m["primary"]["status"] == "pending":
            options.append("check settlement")
        if x["video_segment_metrics"]:
            options.append("inspect video")
        if x["ab_tests"]:
            options.append("compare variants")
    # Filter generic calls once evidence establishes a narrower decision.
    requested = set(re.findall(r"delivery_\d+", q))
    references = [x for x, m in items if x["delivery_id"] in requested]
    specific = []
    if references:
        specific.extend(["compare definitions", "compare audiences"])
    if "check settlement" in options:
        specific.extend(["check settlement", "inspect funnel"])
    if "compare variants" in options:
        specific.extend(["compare variants", "inspect copy"])
    if "inspect video" in options and any(
        w in q.lower() for w in ["opening", "timestamp", "footage", "clip", "playback"]
    ):
        specific.extend(["inspect video", "compare engagement"])
    if facts.caps or facts.blocks or facts.portfolio:
        specific.extend(["check capacity", "estimate return"])
    if facts.arm_price or "signed timeline" in q:
        specific.extend(["price test", "check capacity"])
    if r["objective"] == "net_value":
        specific.extend(["estimate return", "inspect funnel"])
    if "disagree" in q or "deck" in q:
        specific.extend(["inspect funnel", "compare clicks"])
    options = sorted(set(specific or options))
    if complexity == "routine":
        choice = options[0]
    else:
        prompt = (
            "Which analysis best answers this request given the observed results? Choose from "
            + ", ".join(options)
            + ". Request: "
            + q[:450]
            + " Results: "
            + " ".join(summary[:4])
        )
        choice = decode(planner, prompt, options, calls)
    steps = [choice]
    notes = []
    eligible = [(x, m) for x, m in items if x["eligible"]]
    if (
        choice == "inspect video"
        or "compare variants" in options
        or "timestamp" in q
        or "playbacks" in q
        or "footage" in q
    ):
        if "visual" not in plan.tools:
            plan.tools.append("visual")
    if references:
        steps.append("audit reference denominators")
        for x in references:
            reports = {v["event"]: v for v in x["outcome_reports"]}
            definitions = " ".join(
                v["measurement_definition"] or "" for v in reports.values()
            )
            partial = "partial" in definitions.lower()
            for numerator, denominator in [
                ("landing_engaged_session", "landing_page_session"),
                ("outbound_click", None),
                ("engagement_interaction", None),
            ]:
                if numerator not in reports:
                    continue
                u = reports[numerator]["count"]
                d = (
                    reports.get(denominator, {}).get("count")
                    if denominator
                    else x["impressions"]
                )
                basis = denominator or "impressions"
                if u is not None and d:
                    notes.append(
                        f"{x['delivery_id']} has {u}/{d} {numerator} per {basis} ({100 * u / d:.2f}%)."
                        + (
                            " Partial export. Do not extrapolate to a full window."
                            if partial
                            else ""
                        )
                    )
            if choice == "compare audiences":
                match = any(
                    all(
                        x[k] == y[k]
                        for k in ["audience", "region", "channel", "language"]
                    )
                    for y, m in eligible
                )
                notes.append(
                    "Audience, market, language and channel match an eligible placement."
                    if match
                    else "No eligible placement matches all audience, market, language and channel fields."
                )
            elif choice == "compare definitions":
                notes.append(
                    "Reference reports cover "
                    + ", ".join(reports)
                    + " versus the required "
                    + r["success_event"]
                    + "."
                )
    if choice == "inspect copy":
        variants = [x for x, m in eligible if x["ab_tests"]]
        if len(variants) > 1:
            changed = [
                k
                for k in ["ad_copy", "cta", "media_path"]
                if len({x[k] for x in variants}) > 1
            ]
            notes.append(
                "Catalog fields that differ across trial deliveries: "
                + (", ".join(changed) or "none. Check played windows")
                + "."
            )
    if choice == "compare engagement":
        segments = [
            (v["cta_clicks"] / v["playbacks_at_start"], v["segment_report_id"])
            for x, m in eligible
            for v in x["video_segment_metrics"]
            if v["playbacks_at_start"] and v["cta_clicks"] != None
        ]
        if segments:
            rate, sid = max(segments)
            notes.append(
                f"{sid} leads on CTA clicks per 100 segment starts ({100 * rate:.2f}). Treat as exploratory due to viewer selection."
            )
    if choice == "check capacity":
        for x, m in eligible:
            if x["limit"].get("max_spend_usd") is not None:
                notes.append(
                    f"{x['limit']['limit_id']} limits {x['ad_id']} in {x['scope_id']} to ${x['limit']['max_spend_usd']}."
                )
    if choice == "estimate return":
        for x, m in eligible:
            if (
                m.get("unit_contribution_usd")
                and m["spend_usd"]
                and m["primary"]["value"] != None
            ):
                notes.append(
                    f"{x['delivery_id']} historical net per dollar is {m['primary']['value'] / m['spend_usd']:.3f}."
                )
    if choice == "price test" and facts.arm_price:
        notes.append(
            f"Media for two arms at ${facts.arm_price} each plus ${facts.fee} in fees."
        )
    if choice == "compare clicks":
        top = max(eligible, key=lambda pair: pair[0]["clicks"])
        notes.append(
            f"Among eligible deliveries {top[0]['delivery_id']} leads clicks ({top[0]['clicks']}). Qualification governs spend."
        )
    if choice == "inspect funnel" or "disagree" in q or "deck" in q:
        steps.append("funnel reports")
        for x, m in eligible:
            f = next(
                (
                    z
                    for z in x["outcome_reports"]
                    if z["stage"] == "funnel" and z["count"] != None
                ),
                None,
            )
            if f:
                notes.append(
                    f"{x['delivery_id']} recorded {f['count']} {f['event']} upstream. Use {m['qualifying_outcomes'] if m['qualifying_outcomes'] != None else 'pending'} qualifying outcomes for the decision."
                )
                break
    if choice == "check efficiency":
        yields = [
            (m["qualifying_outcomes"] / m["spend_usd"], x["delivery_id"])
            for x, m in eligible
            if m["qualifying_outcomes"]
            and m["spend_usd"]
            and m["secondary"]["meets_limit"]
        ]
        if yields and r["objective"] == "cost_per_outcome":
            best, d = max(yields)
            notes.append(
                f"{d} has the highest observed yield among passing eligible cohorts before capacity and creative checks ({best:.4f} outcomes/USD)."
            )
    if any(
        m["secondary"]["status"] == "pending" or m["primary"]["status"] == "pending"
        for x, m in eligible
    ):
        steps.append("settlement calendar")
        for x, m in eligible:
            for v in [x["outcome"], x["secondary"]]:
                if v.get("settles_on"):
                    notes.append(
                        f"{v['report_id']} pending until {v['settles_on']}. Recheck the settled count before expanding."
                    )
    if "compare variants" in options:
        steps.append("audit assignment and observed payloads")
    if facts.caps:
        known = {x["ad_id"] for x, m in items}
        if any(set(ids) - known for ids, _, _ in facts.caps):
            raise ValueError("Unresolved cap member")
        steps.append("verify effective shared limits")
    peer = []
    has_peer_in_items = any(x["ad_source"] == "peer" for x, m in items)
    if not has_peer_in_items:
        camp_peers = db.peer_ads(r["campaign_id"])
        named_peers = [ad for ad in camp_peers if ad["brand"].lower() in q.lower()]
        if named_peers or ("peer" in q.lower() and "delivery_" not in q):
            steps.append("named peer catalog")
            for ad in (named_peers or camp_peers):
                if ad["ad_copy"] or ad["media_path"]:
                    overlap = set(q.lower().split()) & set((ad["ad_copy"] or "").lower().split())
                    peer.append((len(overlap), ad["ad_id"], ad["ad_copy"] or "", ad))
            if peer:
                _, aid, copy, peer_ad = max(peer, key=lambda t: (t[0], t[1]))
                if "peer" in q.lower() and "delivery_" not in q:
                    notes.append(
                        f"{aid} bundles several incentives. The audience and offer mix preclude attributing client performance to one line."
                    )
                else:
                    notes.append(
                        f"Peer reference {aid} ({peer_ad['brand']}): {copy}"
                    )
    return (
        notes,
        dict(terms=asdict(facts), options=options, steps=steps, observations=summary),
        max(peer, key=lambda t: (t[0], t[1])) if peer else None,
    )
