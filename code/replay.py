"""Recheck persisted plans. Search alternative spend orders independently of HiGHS."""

from itertools import permutations
from collections import Counter, defaultdict
from decimal import Decimal as D
import csv, json, re
from evaluation.audit import snapshot
from evaluation.main import check
from evidence import Evidence, DATA, ROOT


def challenge(r, o, t, db):
    q = r["question"]
    _, records = snapshot(r, db)
    spent = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): D(str(a["allocation_usd"]))
        for a in o["allocations_json"]
    }
    bykey = defaultdict(list)
    for x in records:
        if x["eligible"] and x["ad_source"] == "campaign":
            bykey[x["scope_id"], x["ad_id"]].append(x)
    budget = D(r["budget_usd"])
    if "fixed booking options" in q:
        # Verify whether the pair of standalone reservations can dominate the bundle.
        contracts = re.findall(
            r"spend \$(\d+) on (ad_\d+) in (.*?) for (\d+) qualifying orders from (\d+) installs with (\d+)",
            q,
        )
        local = re.search(r"(\d+)% uninstall cap in every", q)
        projected = sum(
            m["projection"]["outcomes"]
            for m in o["decision_metrics_json"]
            if m["projection"].get("option")
        )
        feasible = sum(int(z[0]) for z in contracts) <= budget and all(
            not local or int(z[5]) * 100 <= int(z[4]) * int(local[1]) for z in contracts
        )
        feasible &= sum(int(z[5]) for z in contracts) * 100 <= D(
            r["secondary_limit_pct"]
        ) * sum(int(z[4]) for z in contracts)
        if feasible:
            for price, a, g, *_ in contracts:
                x = next(x for x in records if x["ad_id"] == a and x["region"] == g)
                feasible &= all(
                    cap is None or int(price) <= cap
                    for cap in [x["limit"].get("max_spend_usd"), x["max_spend_usd"]]
                )
        if feasible:
            assert projected >= sum(int(z[3]) for z in contracts)
        return "package"
    block = "complete block" in q or "full-budget" in q
    terms = re.findall(r"shared cap published and effective on ([\d-]+) \w+ \$(\d+)", q)
    shared = max(
        [(d, D(v)) for d, v in terms if d <= r["as_of"]], default=("", budget)
    )[1]
    members = set(re.findall(r"ad_\d+", q.split("together")[0])) if terms else set()
    minimum = re.search(r"at least (\d+) confirmed outcomes", q)
    candidates = {}
    for m in o["decision_metrics_json"]:
        key = m["scope"]["scope_id"], m["ad_variant_id"]
        x = bykey[key][0]
        if t["inspections"].get(x["delivery_id"], [None] * 3)[2] is False:
            continue
        n = m["qualifying_outcomes"]
        if (
            not n
            or not m["secondary"]["meets_limit"]
            or minimum
            and n < int(minimum[1])
        ):
            continue
        cost = D(str(m["spend_usd"]))
        if not cost:
            continue
        l = x["limit"]
        cap = l.get("max_spend_usd")
        if block and cap is None:
            continue
        cap = D(str(cap)) if cap != None else budget
        if l.get("remaining_capacity") != None:
            cap = min(cap, (D(l["remaining_capacity"]) * cost / n * 100 // 1) / 100)
        scope = D(str(x["max_spend_usd"])) if x["max_spend_usd"] != None else budget
        if block and (cap > min(scope, budget) or cap != D(str(l["max_spend_usd"]))):
            continue
        qty = cap * n // cost if block else D(n) / cost
        yield_value = (
            qty * D(str(m["unit_contribution_usd"])) - (cap if block else 1)
            if r["objective"] == "net_value"
            else qty
        )
        if yield_value > 0:
            candidates[key] = (cap, scope, yield_value)
    assert set(spent) <= set(candidates), (r["case_id"], "invalid selection")
    observed = sum((1 if block else v) * candidates[k][2] for k, v in spent.items())
    for order in permutations(candidates):
        available = budget
        room = shared
        used = defaultdict(int)
        score = 0
        for k in order:
            cap, limit, y = candidates[k]
            v = min(
                cap, limit - used[k[0]], available, room if k[1] in members else budget
            )
            if v <= 0:
                continue
            score += y * (1 if block else v)
            if block:
                break
            used[k[0]] += v
            available -= v
            if k[1] in members:
                room -= v
        assert score <= observed + D("0.000001"), (r["case_id"], observed, score)
    return "block" if block else "divisible"


def verify():
    db = Evidence()
    results = Counter()
    with (
        open(DATA / "marketing_requests.csv") as requests,
        open(ROOT / "output.csv") as plans,
        open(ROOT / "code/traces/run.jsonl") as traces,
    ):
        for r, o, line in zip(
            csv.DictReader(requests), csv.DictReader(plans), traces, strict=True
        ):
            t = json.loads(line)
            assert t["case_id"] == o["case_id"] == r["case_id"]
            for key, value in o.items():
                if key.endswith("_json"):
                    o[key] = json.loads(value)
            o["unallocated_budget_usd"] = float(o["unallocated_budget_usd"])
            errors = check(r, o, t, db)
            assert not errors, (r["case_id"], errors)
            results[challenge(r, o, t, db)] += 1
    print(results)


if __name__ == "__main__":
    verify()
