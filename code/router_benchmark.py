"""Optional offline comparison on the worked sample set only."""

import csv, json, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
from models import Planner, ROOT


def benchmark(folder):
    t = Tokenizer.from_file(str(folder / "qwen.json"))
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    qwen = ort.InferenceSession(str(folder / "model.onnx"), settings)
    flan = Planner()
    truth = {
        x["case_id"]: any(
            v["status"] == "proposed" for v in json.loads(x["comparisons_json"])
        )
        for x in csv.DictReader(open(ROOT / "dataset/sample_output.csv"))
    }
    scores = {k: dict(tp=0, tn=0, fp=0, fn=0, seconds=0) for k in ["flan", "qwen"]}
    for r in csv.DictReader(open(ROOT / "dataset/sample_marketing_requests.csv")):
        prompt = (
            "Does the client want a new A/B experiment proposed? A: Yes. B: No. Answer A or B. Request: "
            + r["question"]
        )
        for k, s in scores.items():
            begin = time.monotonic()
            if k == "flan":
                pred = flan.choose(prompt, 2)[0] == 0
            else:
                ids = np.array(
                    [
                        t.encode(
                            "<|im_start|>user\n"
                            + prompt
                            + "<|im_end|>\n<|im_start|>assistant\n"
                        ).ids
                    ],
                    dtype=np.int64,
                )
                args = {
                    v.name: np.empty((1, 2, 0, 64), np.float32)
                    for v in qwen.get_inputs()[3:]
                }
                args.update(
                    input_ids=ids,
                    attention_mask=np.ones_like(ids),
                    position_ids=np.arange(ids.size)[None],
                )
                logits = qwen.run(["logits"], args)[0][0, -1]
                pred = logits[t.encode("A").ids[0]] > logits[t.encode("B").ids[0]]
            s["seconds"] += time.monotonic() - begin
            s[
                ("t" if pred == truth[r["case_id"]] else "f") + ("p" if pred else "n")
            ] += 1
    print(scores)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
