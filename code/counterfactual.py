"""Lightweight counterfactual decision simulator and sensitivity analyzer."""

import copy
from allocator import optimize


def _obj_score(r, items, alloc):
    """Compute exact objective proxy for a candidate allocation."""
    by_key = {(x["scope_id"], x["ad_id"]): (x, m) for x, m in items}
    obj = r["objective"]
    total = 0.0
    for a in alloc:
        k = (a["scope"]["scope_id"], a["ad_variant_id"])
        x, m = by_key[k]
        amt = a["allocation_usd"]
        if "option" in m.get("projection", {}):
            p = m["projection"]
            if obj == "net_value":
                total += p["outcomes"] * (m.get("unit_contribution_usd") or 0) - amt
            else:
                total += p["outcomes"]
        else:
            n = m.get("qualifying_outcomes") or 0
            cost = m.get("spend_usd") or 1.0
            rate = n / cost
            if obj == "net_value":
                total += amt * (rate * (m.get("unit_contribution_usd") or 0) - 1.0)
            else:
                total += amt * rate
    return round(total, 6)


def _binding_constraint(r, items, alloc, left):
    if not alloc:
        reasons = [reason for x, m in items if x["eligible"] for reason in m.get("restrictions", [])]
        if any("creative" in z for z in reasons):
            return "creative_clearance"
        if any("limit" in z or "safety" in z for z in reasons):
            return "secondary_limit"
        if any("settled" in z or "unavailable" in z for z in reasons):
            return "pending_or_unavailable"
        if any("positive" in z for z in reasons):
            return "negative_projected_net_value"
        return "no_eligible_positive_candidate"
    if left == 0:
        return "budget"
    # Check if every funded item hit a cap or capacity
    by_key = {(x["scope_id"], x["ad_id"]): (x, m) for x, m in items}
    for a in alloc:
        x, m = by_key[(a["scope"]["scope_id"], a["ad_variant_id"])]
        if x["limit"].get("remaining_capacity") is not None:
            return "remaining_capacity"
        if x["limit"].get("max_spend_usd") is not None and abs(a["allocation_usd"] - x["limit"]["max_spend_usd"]) < 0.02:
            return "ad_cap"
        if x["max_spend_usd"] is not None:
            return "scope_cap"
    return "shared_or_discrete_cap"


def analyze(r, items, alloc, left):
    """Run deterministic counterfactual simulations and sensitivity checks without mutating inputs."""
    budget = float(r["budget_usd"])
    base_obj = _obj_score(r, items, alloc)
    binding = _binding_constraint(r, items, alloc, left)
    funded_keys = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in alloc}

    scenarios = {}
    is_package = "fixed booking options" in r["question"].lower()

    # 1. Counterfactual: highest-performing funded ad unavailable / fails clearance
    if alloc and not is_package:
        top_a = max(alloc, key=lambda a: a["allocation_usd"])
        top_key = (top_a["scope"]["scope_id"], top_a["ad_variant_id"])
        items_no_top = copy.deepcopy(items)
        for x, m in items_no_top:
            if (x["scope_id"], x["ad_id"]) == top_key:
                x["cleared"] = False
        alt_alloc, alt_left = optimize(r, items_no_top)
        alt_obj = _obj_score(r, items_no_top, alt_alloc)
        scenarios["drop_top_ad"] = dict(
            dropped=top_a["ad_variant_id"],
            next_alloc=[(a["ad_variant_id"], a["allocation_usd"]) for a in alt_alloc],
            objective_delta=round(alt_obj - base_obj, 4),
        )

    # 2. Counterfactual: budget +/- $25 (for divisible cases)
    if not is_package and "complete block" not in r["question"].lower() and "full-budget" not in r["question"].lower():
        for label, delta in [("budget_minus_25", -25.0), ("budget_plus_25", 25.0)]:
            new_b = round(budget + delta, 2)
            if new_b > 0:
                r_b = dict(r, budget_usd=str(new_b))
                items_b = copy.deepcopy(items)
                a_b, l_b = optimize(r_b, items_b)
                scenarios[label] = dict(
                    budget_usd=new_b,
                    spent_usd=round(new_b - l_b, 2),
                    objective=round(_obj_score(r_b, items_b, a_b), 4),
                )

    # 3. Counterfactual: 10% yield decline
    if alloc and not is_package:
        items_y = copy.deepcopy(items)
        for x, m in items_y:
            if m.get("qualifying_outcomes"):
                m["qualifying_outcomes"] = round(0.9 * m["qualifying_outcomes"], 4)
        a_y, _ = optimize(r, items_y)
        scenarios["yield_minus_10pct"] = dict(
            same_selection={(a["scope"]["scope_id"], a["ad_variant_id"]) for a in a_y} == funded_keys,
            alloc=[(a["ad_variant_id"], a["allocation_usd"]) for a in a_y],
        )

    # 4. Counterfactual: stricter secondary threshold (-1 pp for <=, +1 pp for >=)
    op = r["secondary_operator"]
    bound = float(r["secondary_limit_pct"])
    strict_bound = bound - 1.0 if op == "<=" else bound + 1.0
    if alloc and not is_package and 0 <= strict_bound <= 100:
        items_s = copy.deepcopy(items)
        for x, m in items_s:
            val = m["secondary"]["value"]
            if val is not None:
                m["secondary"]["meets_limit"] = val <= strict_bound if op == "<=" else val >= strict_bound
        a_s, _ = optimize(dict(r, secondary_limit_pct=str(strict_bound)), items_s)
        scenarios["stricter_secondary_1pp"] = dict(
            new_limit_pct=strict_bound,
            changed={(a["scope"]["scope_id"], a["ad_variant_id"]) for a in a_s} != funded_keys,
            alloc=[(a["ad_variant_id"], a["allocation_usd"]) for a in a_s],
        )

    # 5. Sensitivity & stability classification
    headroom_events = []
    for x, m in items:
        if (x["scope_id"], x["ad_id"]) not in funded_keys:
            continue
        s = m["secondary"]
        if s.get("denominator") and s.get("numerator") is not None:
            if op == "<=":
                max_num = int(bound * s["denominator"] // 100)
                headroom_events.append(max_num - s["numerator"])
            else:
                min_num = int(-(-bound * s["denominator"] // 100))
                headroom_events.append(s["numerator"] - min_num)

    has_pending = any(
        x["eligible"] and x["ad_source"] == "campaign" and (
            m["primary"]["status"] == "pending" or m["secondary"]["status"] == "pending"
        )
        for x, m in items
    )
    single_event_fragile = any(h <= 1 for h in headroom_events)
    near_threshold = scenarios.get("stricter_secondary_1pp", {}).get("changed", False)

    if has_pending:
        stability = "pending_dependent"
    elif single_event_fragile:
        stability = "single_event_sensitive"
    elif near_threshold or (scenarios.get("yield_minus_10pct", {}).get("same_selection") is False):
        stability = "near_threshold"
    else:
        stability = "stable"

    note = ""
    if single_event_fragile and min(headroom_events) == 0:
        note = "Funded cohort sits directly on the secondary threshold; one adverse event reverses clearance."
    elif scenarios.get("yield_minus_10pct", {}).get("same_selection") is False:
        note = "A 10% yield decline reverses positive net contribution or rank."

    return dict(
        binding_constraint=binding,
        stability=stability,
        adverse_event_headroom=headroom_events,
        scenarios=scenarios,
        note=note,
    )
