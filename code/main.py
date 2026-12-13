import csv, json, sys, hashlib
from collections import Counter
from agent import Agent
from evidence import DATA, Evidence
from models import ROOT
from evaluation.main import check

CODE = ROOT / "code"
HEADER = (DATA / "output.csv").read_text().strip().split(",")


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def save(path, s):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(s, encoding="utf8")
    tmp.replace(path)


def report(traces):
    counts = Counter()
    ins = Counter()
    outs = Counter()
    lines = []
    for cid, t in traces.items():
        for name, i, o, *_ in t["calls"]:
            counts[name] += 1
            ins[name] += i
            outs[name] += o
        verdict = ", ".join(t["errors"]) or "PASS"
        lines.append(
            f"- {cid} — {verdict}. {t['summary']} Sources include "
            + ", ".join(t["evidence"][:8])
            + f". Retries {len(t['corrections'])}."
        )
    n = len(lines)
    passes = sum(not t["errors"] for t in traces.values())
    print(n, passes, counts, ins, outs, flush=True)
    save(
        CODE / "evaluation/evaluation.md",
        f"""# CampaignIQ verification
{passes} passes and {n - passes} failures across {n} requests. Each verdict covers schema, cited record membership, published snapshots, primary and secondary arithmetic, eligibility, caps, budget, recorded arms and applicable test arithmetic. These checks share the retrieval layer and do not certify semantic or visual correctness, optimality or leaderboard scores. Full source lists and model activity are in traces/run.jsonl.

"""
        + "\n".join(lines),
    )
    total = sum(ins.values()) + sum(outs.values())
    save(
        CODE / "evaluation/usage_report.md",
        f"""# Local ONNX Runtime usage
Final run of {n} requests. Xenova/flan-t5-small quantized used {counts["flan"]} encoder-decoder calls with {ins["flan"]} input tokens and {outs["flan"]} constrained output tokens. Xenova/clip-vit-base-patch32 quantized used {counts["text"]} text calls with {ins["text"]} input tokens and {counts["vision"]} image calls. CLIP returns embeddings with zero generated text tokens. Frames are counted separately from tokenizer IDs.

Overall {sum(counts.values())} calls, {sum(ins.values())} input and {sum(outs.values())} output tokens, {total} tokens or {total / n:.3f} per request. Estimated API cost for each model, overall and per request is USD 0 because inference runs locally. Hardware, downloads, development sessions and sample runs excluded.
""",
    )
    save(
        CODE / "traces/run.jsonl",
        "".join(dump(dict(case_id=k, **t)) + "\n" for k, t in traces.items()),
    )


def run(sample=False, resume=False):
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
            for attempt in range(2):
                o, t = agent.run(r)
                calls.extend(t["calls"])
                errors = check(r, o, t, verifier)
                if not errors:
                    break
                if not attempt:
                    corrections.append(errors)
                    agent.db = Evidence()
            t.update(
                version=version, errors=errors, calls=calls, corrections=corrections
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
        report(traces)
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
