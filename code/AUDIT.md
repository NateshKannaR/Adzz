# CampaignIQ competitive audit

## What the worked examples support

The starting point is the previous repository implementation, rerun before changes. All 37 worked examples were available during development. This is a regression suite. There is no held-out result or leaderboard estimate.

| Check | Before | After |
|---|---:|---:|
| Exact placement, variant, spend and remaining balance | 37/37 | 37/37 |
| Primary metric and status, unit and name | 270/270 | 270/270 |
| Secondary metric, status, unit, name, operator, limit and decision | 270/270 | 270/270 |
| Extra metric pairs beyond the worked plans | 256 | 0 |
| Comparison content checks | 2/9 | 9/9 |
| Creative content checks | 1/7 | 7/7 |

The metric comparison uses an absolute tolerance of 0.005001 to accommodate cent and percentage rounding. Ineligible placements remain in the audit evidence. The original presence-only comparison obscured the following differences.

- The booking decision mixed a text control with the requested video edit. The revised test selects eligible delivered video with segment evidence. The two worked video decisions cite the 3000–4000 ms phone shot and 4000–7800 ms time selector. For the latter, 29/549 versus 7/980 is exploratory. Viewers who reach the selector are a selected population.
- The drink trial varied flavor and composition. The follow-up changes the number of cups while fixing the drink and background. The completed trial reported 18 versus 12 pickups at equal spend.
- The developer copy test preserves video and asks for a starter-test instruction. The retail copy test uses only authorized delivery messaging. Peer incentives are quoted separately.
- Both verification-message experiments replace the instruction in the existing second sentence. The two-arm minimum costs $50. The respective balances of $60 and $30 imply $10 of room and a $20 shortfall.

Run `python3 code/benchmark.py` after the sample command. This offline checker reads worked outputs only during benchmarking. It compares completed IDs, arm membership and distinguishing changes. For proposed trials it checks intervention vocabulary, arm separation, audience control, percentage rule and quoted feasibility fields. For creatives it checks base variant, intervention vocabulary and supplied source IDs. These are sample-specific proxies for semantic agreement. They do not establish exact text equivalence, grade every claim or predict private scores.

## Model selection

The separate zero-shot experiment asked whether a new A/B test was requested, using the same binary options on the 37 requests. FLAN-T5-small produced 7 true positives, 1 true negative, 29 false positives and no false negatives in 0.59 seconds of inference. Qwen2.5-0.5B-Instruct Q4 produced 0 true positives, 29 true negatives, 1 false positive and 7 false negatives in 16.30 seconds. Qwen's higher raw accuracy masks zero recall for the seven proposals. Neither binary classifier is trusted to authorize experiments. The final workflow combines typed facts, mandatory evidence rules and constrained multi-token model selection of further analysis.

To repeat the optional diagnostic, use a separate directory containing the onnx-community/Qwen2.5-0.5B-Instruct tokenizer.json saved as qwen.json and onnx/model_q4.onnx saved as model.onnx. Run `python3 code/router_benchmark.py DIRECTORY` after setting up FLAN. This diagnostic is excluded from final scored usage.

## Validation boundaries

The independent verifier fetches the delivery population and latest reports separately and recomputes financial results. Mutation tests replace the primary retrieval layer with incorrect counts and require the verifier to catch and recover them. The replay command independently tries alternative spend orders and fixed blocks and checks the signed package arithmetic. Enumeration of spend orders is a search for counterexamples, not an optimality proof for arbitrary overlapping limits. It uses the pipeline's visual clearance flags. The two scored package requests exercise combined versus per-market limits. No benchmark claim depends on private labels.
