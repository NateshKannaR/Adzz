# BenX CampaignIQ

Use Python 3.12 with curl and the original challenge tree. If starting from the ZIP, extract its contents into code/ next to dataset/. Run from the repository root in an isolated environment.

```sh
python3 -m pip install -r code/requirements.txt
python3 code/models.py
(cd .models && sha256sum -c ../code/models.sha256)
python3 code/test_agent.py
python3 code/test_adversarial.py
python3 code/main.py --sample
python3 code/benchmark.py
python3 code/main.py
python3 code/replay.py
```

The full main.py run regenerates output.csv, the JSONL run trace, evaluation and usage reports. It calls Agent.run(request) for each request. The CSV writer checks round-trip equality, one physical line per request and header order before replacing the destination. Inspect failures before using output. Use --resume after interruption with unchanged model files and media. Saved cases include a code, request, SQLite and brief fingerprint. Start without --resume for a fresh cost report. Checkpoints contain campaign data and stay local.

## Implementation and verification matrix

| Requirement | Implementation | Check |
|---|---|---|
| Request interpretation | `planning.assess_complexity` routes routine vs complex cases (`149` routine, `351` complex on scored run); Planner + `planning.investigate` use constrained FLAN-T5 decoding on complex cases while `planning.terms` parses dated constraints and trial costs | `test_agent.py`, `test_adversarial.py`, and `traces/run.jsonl` |
| Campaign, scope and eligibility | Evidence.collect attaches SQLite files read-only, uses campaign and case filters, follows delivery IDs and separately permits named peer records | test_scopes and test_cutoff |
| Time, definitions and missing data | Select latest published matching event and guard per delivery, exclude operational exports, require effective limits, preserve nulls | test_cutoff, test_status and sample benchmark |
| Cost, outcome and contribution | evidence.metrics sums spend and qualifying counts before dividing. Net equals units times contribution after incentives minus spend. Secondary percentages use summed compatible counts. | test_weight and independent metric recalculation |
| Visual and copy evidence | Inspector samples frames inside reported windows, computes CLIP similarities, uses copy terms, asset metadata, CTA, brightness and language script. Cache keys include SHA-256, timestamp and pipeline version, with per-file metadata/hash caching. | Inspect source IDs and trace frame times against originals |
| Comparisons | comparison.completed checks actual copy, media, window and CTA differences, separates distinct scopes and reports assignment audit and arm counts. Proposed tests are separate from rollout. | test_multivariate and test_test_cost |
| Budget & Counterfactuals | allocator.optimize maximizes qualifying yield or net per dollar with HiGHS in cents and per-scope, per-line and shared bounds. `counterfactual.py` evaluates sensitivity, binding constraints, and stability classes (`stable`, `near_threshold`, `pending_dependent`, `single_event_sensitive`). | `test_fixed`, `test_scopes`, `test_adversarial.py`, `evaluation.main.check` |
| Uncertainty | One adverse event, fixed cohort worst case where requested, historical yield and a 10% downside scenario | Inspect decision metrics. Scenarios are assumptions, not confidence intervals. |
| Independent Challenger & Recovery | `challenger.py` audits allocations against verifier SQLite records (future cutoffs, missed reports, swaps, bounds, visual grounding, multivariate caveats). `evaluation.main` checks schema, provenance, math, and categorizes errors across 6 dimensions (`structural_validity`, `mathematical_correctness`, `evidence_correctness`, `semantic_completeness`, `creative_grounding`, `decision_feasibility`). | `test_corruptions`, `test_adversarial.py`, and `evaluation/evaluation.md` |
| Usage and artifacts | main.report aggregates actual local calls including uncached image/text encodings and cache hits | Reconcile JSONL calls with usage_report.md and verify ZIP integrity |

## Runtime and boundaries

Local ONNX Runtime CPU inference uses quantized Xenova/flan-t5-small and Xenova/clip-vit-base-patch32. Set MODEL_DIR to an alternate directory with the same model interfaces and THREADS to bound CPU work. Default concurrency is two intra-op threads with one request at a time. No API key or remote inference service is used. Downloading the public weights requires internet access. Verify hashes since upstream main may change. CPU kernels, decoder versions, near ties and model revisions can affect output. No generated free-form text is executed. Model outputs are restricted to selections and embeddings.

The primary and secondary rules in the request control calculations. Historical performance is a proxy for marginal response. The LP assumes linear scalable yield within authorized limits. It does not estimate saturation. A zero conversion cohort has undefined cost per outcome. Signed projections take precedence for fixed packages. Clicks and segment engagement inform investigation only.

The evaluator uses independent SQL but shares schema assumptions and some business definitions. A single targeted correction is allowed. Unsupported failures stay visible. The evaluator cannot certify causality, OCR, exact frame semantics or every natural-language condition. Rules for quoted prices, dates and bundle structures target the supplied wording. Visual matches are retrieval hypotheses. No speech recognition or general natural-language fact checker is included. The model router is intentionally narrow and deterministic policies enforce hard constraints. This is a local batch solution without a hosted-provider adapter.


## Audit materials

See AUDIT.md for before-and-after comparisons and the optional larger-model diagnostic. The runtime loads observations.json, a reviewed visual index keyed by media SHA-256 and millisecond timestamp. It contains descriptions of inspected media without prices, verdicts or allocations. For video, only notes inside the played window are exposed. Unknown media uses direct CLIP similarity and sampled timestamps. The evaluator verifies source membership and segment boundaries. It cannot independently verify the meaning of every scene.

The replay script checks the serialized plans against the audit database and tries alternative orderings of supported placements. Run it on the supplied challenge size. Permutation search would be expensive on a much larger placement set.
