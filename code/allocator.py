import re, math
import numpy as np
from planning import terms
from scipy.optimize import linprog


def optimize(r, items):
    q = r["question"]
    budget = float(r["budget_usd"])
    contract = terms(r)
    if contract.portfolio:
        return packages(r, items)
    fixed = contract.blocks
    sizes = []
    weights = []
    scopes = {}
    least = contract.minimum
    for x, m in items:
        l = x["limit"]
        cap = l.get("max_spend_usd")
        s = x["scope_id"]
        scopes[s] = x["max_spend_usd"]
        n = m["qualifying_outcomes"]
        cost = m["spend_usd"]
        reasons = []
        if not x["eligible"] or x["ad_source"] != "campaign":
            reasons.append("outside approved scope")
        if not x.get("cleared", True):
            reasons.append("creative clearance")
        if not n or (least and n < least) or not cost:
            reasons.append("insufficient settled outcomes")
        if m["secondary"]["meets_limit"] != True:
            reasons.append("limit failed or unresolved")
        if "extra_secondary_check" in m and not m["extra_secondary_check"]["meets_limit"]:
            reasons.append("separate safety check failed or unresolved")
        if m["primary"]["value"] is None:
            reasons.append("primary unavailable")
        size = budget if cap is None else cap
        if l.get("remaining_capacity") != None and n:
            size = min(size, l["remaining_capacity"] * cost / n)
        if not size:
            reasons.append("no capacity")
        eff = (n or 0) / (cost or 1)
        if r["objective"] == "net_value":
            eff = eff * m["unit_contribution_usd"] - 1
        if fixed:
            proj = m.get("projection", {})
            eff = (
                proj.get("net_usd" if r["objective"] == "net_value" else "outcomes")
                or 0
            )
            if (
                cap == None
                or cap > budget
                or size < cap
                or (scopes[s] != None and cap > scopes[s])
            ):
                reasons.append("block outside capacity")
        if eff <= 0:
            reasons.append("no positive projected yield")
        m["restrictions"] = reasons
        cents = 0 if reasons else math.floor(size * 100 + 1e-7)
        if cents > 0 and l.get("remaining_capacity") != None and n:
            if cents * n > l["remaining_capacity"] * round(cost * 100):
                cents = max(0, cents - 1)
        sizes.append(cents)
        weights.append(eff)
    if not items:
        return [], budget
    if fixed:
        i = max(range(len(items)), key=lambda j: weights[j] if sizes[j] else -1e99)
        amounts = [v if j == i else 0 for j, v in enumerate(sizes)]
    else:
        A = [[1] * len(items)]
        b = [round(budget * 100)]
        for s, cap in scopes.items():
            if cap != None:
                A.append([int(x["scope_id"] == s) for x, m in items])
                b.append(round(cap * 100))
        for targets, effective, ceiling in contract.caps:
            A.append([int(x["ad_id"] in targets) for x, m in items])
            b.append(round(ceiling * 100))
        res = linprog(
            -np.array(weights),
            A_ub=A,
            b_ub=b,
            bounds=[(0, v) for v in sizes],
            method="highs",
            integrality=1,
        )
        if not res.success:
            raise ValueError(res.message)
        amounts = [round(z) for z in res.x]
    alloc = [
        dict(ad_variant_id=m["ad_variant_id"], scope=m["scope"], allocation_usd=v / 100)
        for (_, m), v in zip(items, amounts)
        if v
    ]
    return alloc, round(budget - sum(amounts) / 100, 2)


def packages(r, items):
    """Enumerate overlapping bundle versus subsets of standalone contracts."""
    from itertools import combinations

    q = r["question"]
    budget = float(r["budget_usd"])
    singles = re.findall(
        r"spend \$(\d+) on (ad_\d+) in (.*?) for (\d+) qualifying orders from (\d+) installs with (\d+) expected",
        q,
    )
    contracts = [
        (a, region, int(p), int(n), int(d), int(u)) for p, a, region, n, d, u in singles
    ]
    bundle = []
    for p, region, a, n in re.findall(
        r"\$(\d+) on ([A-Za-z][A-Za-z\s-]+?) (ad_\d+) for (\d+)", q
    ):
        u, d = re.search(
            r"(\d+)(?: uninstall)? from (\d+) " + re.escape(region) + " installs", q
        ).groups()
        bundle.append((a, region, int(p), int(n), int(d), int(u)))
    options = [
        list(c)
        for k in range(1, len(contracts) + 1)
        for c in combinations(contracts, k)
    ] + [bundle]
    lookup = {(x["ad_id"], x["region"]): (x, m) for x, m in items if x["eligible"]}
    local = re.search(r"(\d+)% uninstall cap in every", q)
    feasible = []
    for opt in options:
        if not opt or sum(v[2] for v in opt) > budget:
            continue
        if sum(v[5] for v in opt) * 100 > sum(v[4] for v in opt) * float(
            r["secondary_limit_pct"]
        ):
            continue
        if local and any(v[5] * 100 > v[4] * int(local[1]) for v in opt):
            continue
        if all(
            (a, g) in lookup
            and all(
                cap == None or p <= cap
                for cap in [
                    lookup[a, g][0]["max_spend_usd"],
                    lookup[a, g][0]["limit"].get("max_spend_usd"),
                ]
            )
            for a, g, p, *_ in opt
        ):
            feasible.append(opt)
    best = max(
        feasible,
        key=lambda opt: (
            sum(
                v[3] * (lookup[v[0], v[1]][1].get("unit_contribution_usd") or 0) - v[2]
                for v in opt
            )
            if r["objective"] == "net_value"
            else sum(v[3] for v in opt)
        ),
        default=[],
    )
    out = []
    for a, g, p, n, d, u in best:
        x, m = lookup[a, g]
        m["projection"] = dict(
            status="projected",
            option="bundle" if best == bundle else "standalone",
            spend_usd=p,
            outcomes=n,
            installs=d,
            uninstalls=u,
        )
        out.append(dict(ad_variant_id=a, scope=m["scope"], allocation_usd=p))
    return out, budget - sum(v[2] for v in best)
