import csv, json, collections, glob

a = list(csv.DictReader(open(".run/sample.csv")))
b = list(csv.DictReader(open("dataset/sample_output.csv")))


def metrics(r):
    return {
        (m["ad_variant_id"], m["scope"]["scope_id"]): m
        for m in json.loads(r["decision_metrics_json"])
    }


for k in ["primary", "secondary"]:
    total = good = status = 0
    for x, y in zip(a, b):
        for key, m in metrics(y).items():
            u = metrics(x).get(key, {}).get(k, {})
            v = m[k]
            total += 1
            status += u.get("status") == v["status"]
            good += u.get("value") == v["value"] or (
                u.get("value") != None
                and v["value"] != None
                and abs(u["value"] - v["value"]) < 0.0051
            )
    print(k, total, good, status)
for k in ["creative_recommendations_json", "comparisons_json", "evidence_refs_json"]:
    print(
        k,
        sum(bool(json.loads(x[k])) == bool(json.loads(y[k])) for x, y in zip(a, b)),
        [
            (x["case_id"], len(json.loads(x[k])), len(json.loads(y[k])))
            for x, y in zip(a, b)
            if bool(json.loads(x[k])) != bool(json.loads(y[k]))
        ],
    )
for x in a:
    if "estimated_cost_usd" in x["comparisons_json"]:
        print(x["case_id"], json.loads(x["comparisons_json"])[-1]["estimated_cost_usd"])
