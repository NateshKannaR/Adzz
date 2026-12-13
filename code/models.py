import os, re, subprocess
from pathlib import Path
from dataclasses import dataclass
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.getenv("MODEL_DIR", ROOT / ".models"))
MODELS = {
    "Xenova/flan-t5-small": ("", ["encoder", "decoder"]),
    "Xenova/clip-vit-base-patch32": ("clip", ["vision", "text"]),
}
if __name__ == "__main__":
    for name, (folder, parts) in MODELS.items():
        path = BASE / folder
        path.mkdir(exist_ok=True, parents=True)
        for f in ["tokenizer.json"] + [f"onnx/{p}_model_quantized.onnx" for p in parts]:
            dest = path / Path(f).name
            if not dest.exists():
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "4",
                        "--max-time",
                        "1200",
                        f"https://huggingface.co/{name}/resolve/main/{f}",
                        "-o",
                        str(dest) + ".part",
                    ],
                    check=True,
                )
                Path(str(dest) + ".part").replace(dest)


def session(p):
    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.getenv("THREADS", 2))
    return ort.InferenceSession(
        str(BASE / (p + "_model_quantized.onnx")), o, providers=["CPUExecutionProvider"]
    )


@dataclass
class Plan:
    route: str
    tools: list
    tokens: int
    objective: str
    event: str
    cutoff: str
    budget: float
    guard: list


class Planner:
    def __init__(self):
        self.t = Tokenizer.from_file(str(BASE / "tokenizer.json"))
        self.enc = session("encoder")
        self.dec = session("decoder")

    def __call__(self, r):
        q = r["question"]
        prompt = (
            "Classify the main task. A: allocate funds. B: design an experiment. C: inspect creative assets. D: evaluate a benchmark. E: forecast outcomes. Choose one letter. Request: "
            + q
            + " Answer:"
        )
        index, tokens = self.choose(prompt, 5)
        label = ["allocation", "experiment", "visual", "benchmark", "forecast"][index]
        tools = {"reports", "scopes", "limits", "comparison", label}
        for k, pattern in [
            (
                "visual",
                "creative|video|image|caption|opening|test|placement|pilot|copy|artwork",
            ),
            ("experiment", "test|comparison|experiment|A/B"),
            ("benchmark", "peer|benchmark|reference extract"),
            ("forecast", "project|block|reservation|worst"),
        ]:
            if re.search(pattern, q, re.I):
                tools.add(k)
        return Plan(
            label,
            sorted(tools),
            tokens,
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

    def choose(self, prompt, size):
        x = np.array([self.t.encode(prompt).ids[:384]], dtype=np.int64)
        mask = np.ones_like(x)
        h = self.enc.run(None, dict(input_ids=x, attention_mask=mask))[0]
        y = self.dec.run(
            ["logits"],
            dict(
                input_ids=np.array([[0]], np.int64),
                encoder_attention_mask=mask,
                encoder_hidden_states=h,
            ),
        )[0]
        return int(
            np.argmax(y[0, 0, [self.t.encode(k).ids[0] for k in "ABCDE"[:size]]])
        ), x.size

    def edit(self, r, x, calls):
        event = r["success_event"].replace("_", " ")
        options = [
            "Lead with eligibility for " + event,
            "Move the call to action earlier in the caption",
            "Lead with the customer benefit from the existing offer",
            "State the verification step in the first line",
        ]
        prompt = (
            "Choose the single copy edit most relevant to the request. Request: "
            + r["question"][:460]
            + " Existing copy: "
            + (x["ad_copy"] or "")[:200]
            + " "
            + " ".join(k + ": " + v for k, v in zip("ABCD", options))
            + " Answer with a letter."
        )
        idx, n = self.choose(prompt, len(options))
        calls.append(["flan", n, 1, "edit", options[idx]])
        return options[idx]
