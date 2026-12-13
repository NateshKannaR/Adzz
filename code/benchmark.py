"""Offline reference comparison. Never imported by the planner or scorer."""

import csv, json, sys, re
from collections import Counter
from pathlib import Path


def load(path):
    with open(path, encoding="utf8") as f:
        rows = list(csv.DictReader(f))
        data = {
            x["case_id"]: {
                k: json.loads(v) if k.endswith("_json") else v for k, v in x.items()
            }
            for x in rows
        }
        assert len(rows) == len(data)
        return data


def scaled(a, b):
    return a == b or (a is not None and b is not None and abs(a - b) <= 0.005001)


def match(a, b):
    return scaled(a["value"], b["value"]) and all(
        a.get(k) == b[k]
        for k in ["name", "status", "unit", "operator", "limit", "meets_limit"]
        if k in b
    )


def intent(text):
    # Review vocabulary applies only to the sample benchmark. Require the distinguishing cue.
    text = text.lower()
    tags = {
        "selector": ("pickup-time selector", "pickup selector", "pickup time selector"),
        "order ahead": ("order ahead", "order-ahead"),
        "cup": ("two cups", "two identical cups", "two-cup", "number of oolong cups"),
        "verification": ("second sentence", "sentence 2"),
        "delivery": ("delivery copy", "delivery message", "delivery line"),
        "starter": ("starter-test", "starter test"),
    }
    return {tag for tag, variants in tags.items() if any(k in text for k in variants)}


def creative(a, b):
    same = a["ad_variant_id"] == b["ad_variant_id"]
    cue = intent(b["proposed_change"] + " " + b["element"])
    return (
        same
        and bool(cue)
        and cue <= intent(a["proposed_change"] + " " + a["element"])
        and (not b.get("source_id") or b["source_id"] == a.get("source_id"))
    )


def comparison(a, b):
    if (a["status"], a["comparison_id"]) != (b["status"], b["comparison_id"]):
        return False
    if a["status"] == "analyzed":
        return (
            set(a["arms"]) == set(b["arms"])
            and all(k in a["finding"] for k in b["arms"])
            and (
                "composition" not in str(b["varied"])
                or all(k in str(a["varied"]) for k in ["flavor", "composition"])
            )
            and ("video" not in str(b["varied"]) or "attachment" in str(a["varied"]))
        )
    cue = intent(" ".join(b["arms"] + b["varied"]))
    return (
        bool(cue)
        and cue <= intent(" ".join(a["arms"] + a["varied"]))
        and len(set(a["arms"])) == 2
        and "audience" in str(a["held_fixed"])
        and "%" in a["decision_rule"]
        and all(
            a.get(k) == b[k]
            for k in ["estimated_cost_usd", "available_for_test_usd", "fits_budget"]
            if k in b
        )
    )


def evaluate(path):
    a = load(path)
    b = load("dataset/sample_output.csv")
    assert set(a) == set(b)
    scores = Counter()

    def allocations(r):
        return sorted(
            (v["scope"]["scope_id"], v["ad_variant_id"], v["allocation_usd"])
            for v in r["allocations_json"]
        )

    def metrics(r):
        return {
            (v["scope"]["scope_id"], v["ad_variant_id"]): v
            for v in r["decision_metrics_json"]
        }

    for cid, y in b.items():
        x = a[cid]
        scores["allocations"] += allocations(x) == allocations(y) and float(
            x["unallocated_budget_usd"]
        ) == float(y["unallocated_budget_usd"])
        u, v = metrics(x), metrics(y)
        scores["extra pairs"] += len(u.keys() - v.keys())
        scores["missing pairs"] += len(v.keys() - u.keys())
        scores["expected pairs"] += len(v)
        for k in ["primary", "secondary"]:
            scores[k] += sum(match(u[key][k], m[k]) for key, m in v.items() if key in u)
        for key, fn in [
            ("comparisons", comparison),
            ("creative_recommendations", creative),
        ]:
            pred = x[key + "_json"]
            ref = y[key + "_json"]
            scores[key + " expected"] += len(ref)
            scores[key + " extra"] += max(0, len(pred) - len(ref))
            hits = sum(fn(p, t) for p, t in zip(pred, ref))
            scores[key + " matched"] += hits
            if hits != len(ref) or len(pred) != len(ref):
                print(cid, key, hits, "/", len(ref))
    print(dict(scores))


if __name__ == "__main__":
    evaluate(sys.argv[1] if len(sys.argv) > 1 else ".run/sample.csv")
