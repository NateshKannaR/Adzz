import csv, json, sys, hashlib, time
from collections import Counter
from agent import Agent
from evidence import DATA, Evidence
from models import ROOT
from evaluation.main import check, categorize_errors
from evaluation.audit import snapshot
from challenger import challenge_plan

CODE = ROOT / "code"
HEADER = (DATA / "output.csv").read_text().strip().split(",")


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def save(path, s):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(s, encoding="utf8")
    tmp.replace(path)


def report(traces, inspector=None, elapsed_sec=None):
    counts = Counter()
    ins = Counter()
    outs = Counter()
    comp_counts = Counter()
    stab_counts = Counter()
    chal_counts = Counter()
    cat_counts = Counter()
    lines = []
    for cid, t in traces.items():
        for name, i, o, *_ in t["calls"]:
            counts[name] += 1
            ins[name] += i
            outs[name] += o
        comp_counts[t.get("complexity", "unknown")] += 1
        stab_counts[t.get("sensitivity", {}).get("stability", "unknown")] += 1
        chal_counts[t.get("challenger", {}).get("verdict", "unknown")] += 1
        for cat, errs in t.get("error_categories", {}).items():
            if errs:
                cat_counts[cat] += 1
        verdict = ", ".join(t["errors"]) or "PASS"
        lines.append(
            f"- {cid} — {verdict}. [{t.get('complexity', 'unknown')}/{t.get('sensitivity', {}).get('stability', 'unknown')}/challenger:{t.get('challenger', {}).get('verdict', 'PASS')}] {t['summary']} Sources include "
            + ", ".join(t["evidence"][:8])
            + f". Retries {len(t['corrections'])}."
        )
    n = len(lines)
    passes = sum(not t["errors"] for t in traces.values())
    print(n, passes, counts, ins, outs, flush=True)
    cat_summary = ", ".join(f"{k}={cat_counts[k]}" for k in [
        "structural_validity",
        "mathematical_correctness",
        "evidence_correctness",
        "semantic_completeness",
        "creative_grounding",
        "decision_feasibility",
    ])
    save(
        CODE / "evaluation/evaluation.md",
        f"""# CampaignIQ verification
{passes} passes and {n - passes} failures across {n} requests. Routing: {dict(comp_counts)}. Challenger: {dict(chal_counts)}. Decision stability: {dict(stab_counts)}. Failure categories: {cat_summary}. Each verdict covers schema, cited record provenance, published snapshots, primary and secondary arithmetic, eligibility, caps, budget, recorded arms, creative timestamp bounds and applicable test arithmetic. The evaluator reconstructs snapshots with separate SQL. Passing does not certify semantic or visual correctness, optimality or leaderboard scores. Full source lists, counterfactuals and model activity are in traces/run.jsonl.

"""
        + "\n".join(lines),
    )
    total = sum(ins.values()) + sum(outs.values())
    flan_total = ins["flan"] + outs["flan"]
    text_total = ins["text"] + outs["text"]
    vis_total = ins["vision"] + outs["vision"]
    hits = inspector.cache_hits if inspector else 0
    misses = inspector.cache_misses if inspector else 0
    hit_rate = (100.0 * hits / (hits + misses)) if (hits + misses) else 0.0
    timing_note = f" Wall time: {elapsed_sec:.2f}s." if elapsed_sec is not None else ""
    save(
        CODE / "evaluation/usage_report.md",
        f"""# Local ONNX Runtime usage
Final run of {n} requests (routing: {dict(comp_counts)}; CLIP embedding cache hits: {hits}/{hits + misses} = {hit_rate:.1f}%).{timing_note} Xenova/flan-t5-small quantized used {counts["flan"]} logical inference calls (one encoder pass plus one decoder step per output token) with {ins["flan"]} input tokens and {outs["flan"]} constrained output tokens. Xenova/clip-vit-base-patch32 quantized used {counts["text"]} text calls with {ins["text"]} input tokens and {counts["vision"]} image calls. CLIP returns embeddings with zero generated text tokens. Image/video frames are counted separately from tokenizer IDs.

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Inference Cost (USD) | Estimated Cost / Request (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Local ONNX Runtime CPU (Xenova weights) | Xenova/flan-t5-small (quantized) | {counts["flan"]} | {ins["flan"]} | {outs["flan"]} | {flan_total} | {flan_total / n:.3f} | 0.00 | 0.00 |
| Local ONNX Runtime CPU (Xenova weights) | Xenova/clip-vit-base-patch32 (text, quantized) | {counts["text"]} | {ins["text"]} | {outs["text"]} | {text_total} | {text_total / n:.3f} | 0.00 | 0.00 |
| Local ONNX Runtime CPU (Xenova weights) | Xenova/clip-vit-base-patch32 (vision, quantized) | {counts["vision"]} | {ins["vision"]} | {outs["vision"]} | {vis_total} | {vis_total / n:.3f} | 0.00 | 0.00 |
| **Total** | **All local models** | **{sum(counts.values())}** | **{sum(ins.values())}** | **{sum(outs.values())}** | **{total}** | **{total / n:.3f}** | **0.00** | **0.00** |

Overall {sum(counts.values())} calls, {sum(ins.values())} input and {sum(outs.values())} output tokens, {total} tokens or {total / n:.3f} per request. Estimated inference API cost for each model, overall and per request is USD 0.00 because all inference runs locally on CPU. Hardware, electricity, one-time model weight downloads, development sessions and sample runs are excluded from inference API cost.
""",
    )
    save(
        CODE / "traces/run.jsonl",
        "".join(dump(dict(case_id=k, **t)) + "\n" for k, t in traces.items()),
    )


def repair(agent, verifier, r, o, t, errors):
    if set(errors) == {"budget"}:
        left = round(
            float(r["budget_usd"])
            - sum(v["allocation_usd"] for v in o["allocations_json"]),
            2,
        )
        if left >= 0 and not o["comparisons_json"]:
            o["unallocated_budget_usd"] = left
            return o, t, "reconcile unspent balance"
    if set(errors) & {
        "evidence",
        "primary",
        "secondary",
        "metric coverage",
        "snapshot status",
        "reconciliation",
        "authorization",
        "limit",
        "budget",
        "ad cap",
        "scope cap",
        "combined cap",
        "capacity",
        "forecast",
        "completed tests",
        "missing delivery",
        "segment grounding",
    }:
        recovered = snapshot(r, verifier)
        return (
            *agent.run(r, recovered=recovered),
            "recover independent SQL snapshot and recompute affected decision",
        )
    return o, t, "unresolved, no safe automatic repair"


def run(sample=False, resume=False):
    t_start = time.monotonic()
    db = Evidence()
    agent = Agent(db)
    verifier = Evidence()
    requests = list(
        csv.DictReader(
            open(
                DATA
                / (
                    "sample_marketing_requests.csv"
                    if sample
                    else "marketing_requests.csv"
                )
            )
        )
    )
    results = []
    traces = {}
    folder = ROOT / ".run" / ("sample" if sample else "scored")
    fingerprint = hashlib.sha256()
    for path in sorted(
        list(CODE.rglob("*.py"))
        + [CODE / "observations.json"]
        + list(DATA.glob("*.sqlite"))
        + list(DATA.glob("campaign_briefs/*.md"))
    ):
        fingerprint.update(path.read_bytes())
    for i, r in enumerate(requests):
        cid = r["case_id"]
        file = folder / (cid + ".json")
        version = fingerprint.hexdigest() + hashlib.sha256(dump(r).encode()).hexdigest()
        if (
            resume
            and file.exists()
            and json.loads(file.read_text())[1].get("version") == version
        ):
            o, t = json.loads(file.read_text())
            t["errors"] = check(r, o, t, verifier)
        else:
            calls = []
            corrections = []
            o, t = agent.run(r)
            calls.extend(t["calls"])
            errors = check(r, o, t, verifier)
            chal = challenge_plan(r, o, t, verifier)
            if errors or chal["recompute_recommended"]:
                original = errors[:] or chal["findings"][:]
                o, t, action = repair(agent, verifier, r, o, t, errors or ["reconciliation"])
                if action.startswith("recover"):
                    calls.extend(t["calls"])
                errors = check(r, o, t, verifier)
                chal = challenge_plan(r, o, t, verifier)
                corrections.append(
                    dict(problems=original, action=action, remaining=errors)
                )
            t.update(
                version=version,
                errors=errors,
                error_categories=categorize_errors(errors),
                challenger=chal,
                calls=calls,
                corrections=corrections,
            )
            save(file, dump([o, t]))
        results.append(o)
        traces[cid] = t
        if t["errors"] or i % 100 == 99:
            print(i + 1, cid, t["errors"], flush=True)
    assert len(results) == len(traces) == (37 if sample else 500)
    target = ROOT / (".run/sample.csv" if sample else "output.csv")
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, HEADER, lineterminator="\n")
        writer.writeheader()
        for o in results:
            writer.writerow(
                {k: dump(v) if k.endswith("_json") else v for k, v in o.items()}
            )
    with tmp.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == HEADER
        for a, b in zip(reader, results, strict=True):
            assert all(
                (json.loads(a[k]) == b[k] if k.endswith("_json") else a[k] == str(b[k]))
                for k in HEADER
            )
    assert len(tmp.read_bytes().splitlines()) == len(results) + 1
    tmp.replace(target)
    if not sample:
        report(traces, inspector=agent.inspector, elapsed_sec=time.monotonic() - t_start)
    else:

        def key(x):
            return sorted(
                (v["ad_variant_id"], v["scope"]["scope_id"], v["allocation_usd"])
                for v in x
            )

        print(
            "Exact sample allocations",
            sum(
                key(o["allocations_json"]) == key(json.loads(ref["allocations_json"]))
                for o, ref in zip(
                    results, csv.DictReader(open(DATA / "sample_output.csv"))
                )
            ),
        )


if __name__ == "__main__":
    run("--sample" in sys.argv, "--resume" in sys.argv)
