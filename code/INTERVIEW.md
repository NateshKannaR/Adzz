# BenX CampaignIQ — Competition Interview Preparation

## Competitive Technical Pitch: What Makes CampaignIQ Different
- **Evidence-grounded autonomous investigation**: All facts trace to read-only SQLite rows (`case_id`, `campaign_id`, `as_of` cutoff) and SHA-256 hashed media observations, checked by provenance validation rather than ID existence alone.
- **Historical cutoff correctness & snapshot deduplication**: Strict `reported_on <= as_of` and `effective_on <= as_of` gating prevents future revision leaks and cumulative snapshot double-counting, while preserving `null` vs settled `0` distinctions.
- **Multimodal creative inspection**: Quantized CLIP ViT-B/32 ONNX embeddings paired with token, CTA, brightness, Unicode script, and video playback-window verification (`video_segment_metrics` bounds).
- **Constrained mathematical optimization**: Unconditional integer-cent HiGHS MILP (`scipy.optimize.linprog(..., integrality=1)`) plus exact enumeration for indivisible blocks and overlapping bundle/standalone packages, verified independently by exhaustive replay (`replay.py`).
- **Counterfactual sensitivity & independent challenger verification**: `counterfactual.py` tests constraint dominance and stability (`stable`, `near_threshold`, `pending_dependent`, `single_event_sensitive`), while `challenger.py` audits proposed plans against verifier SQLite data before finalizing.
- **Adversarial generalization testing & local efficiency**: Tested on a 24-test paraphrase, mutation, and fault-injection suite (`test_adversarial.py`, improving from 16/20 on baseline to 24/24); adaptive `routine` vs `complex` routing plus media metadata/CLIP caching reduced FLAN calls by `27.3%` and total tokens by `23.2%` across 500 scored requests with `$0.00` inference API cost and zero regressions on allocations or metrics.

### Baseline vs. Enhanced Benchmark Summary (Verified)
| Metric / Check | Baseline (Turn 1) | Enhanced (Turn 2) | Delta |
|---|---:|---:|---:|
| Unit & Regression Tests (`test_agent.py`) | 17/17 (`22.665s`) | 17/17 (`35.373s`) | Maintained (0 failures) |
| Adversarial & Generalization Suite (`test_adversarial.py`) | 16/20 passed | 24/24 (`14.908s`) | +4 fixes + 4 new module checks |
| Sample Benchmark (`main.py --sample` + `benchmark.py`) | 37/37 alloc, 270/270 pri/sec, 9/9 comp, 7/7 creative | 37/37 alloc, 270/270 pri/sec, 9/9 comp, 7/7 creative | Zero regression |
| Full 500 Scored Cases (`main.py`) | 500/500 PASS (`1m15.164s`) | 500/500 PASS (`1m37.013s`) | Zero constraint violations |
| Replay Optimality Verification (`replay.py`) | 500/500 (`1.280s`) | 500/500 (`2.357s`) | Maintained |
| FLAN-T5 Calls (500 cases) | 1,090 | 792 (`149 routine / 351 complex`) | **-27.3%** |
| Total Local Tokens (500 cases) | 157,952 (`315.904`/req) | 121,380 (`242.760`/req) | **-23.2%** |
| CLIP Cache Hits | Baseline unlogged | `2,180 / 2,648` (`82.3%`) | Repeated media skipped |
| Output Stability vs Baseline (500 cases) | — | 0 diffs in allocations, unallocated, metrics, creative recs, comparisons | Only `evidence_refs_json` omits unused frame suffixes on skipped routine reviews |

---

## End-to-End Case Walkthrough (Honest Demo)

Take **case_452** (`campaign_16`, Amul Parlours, budget `\$150`, `as_of=2026-06-15`, `objective=cost_per_outcome`, `secondary_metric=invalid_campaign_code_rate <= 10%`) or **case_642 / case_643** (`campaign_23`, Stripe Payment Links, fixed 100-checkout cohort with worst-case routing audit):

### Walkthrough A — Placement Clearance & Optimization (`case_452`)
1. **Request & Brief Retrieval (`evidence.py`)**: Load the campaign brief for `campaign_16` and query SQLite read-only (`case_scopes` joined with `delivery_report` and `ads`) filtered strictly by `case_id='case_452'`, `campaign_id='campaign_16'`, and `delivery_date <= '2026-06-15'`. This returns two eligible scopes (`scope_1296` in Nashik with `ad_71`, `delivery_2259`; `scope_1297` in Parbhani with `ad_72`, `delivery_2260`) and one ineligible scope (`scope_1298` with `ad_73`).
2. **Temporal Cutoff & Metric Pooling (`evidence.py`)**: For each delivery, select the latest `outcome_reports` row (`stage='outcome'`, `event='verified_eligible_parlour_purchase'`, excluding operational exports, `reported_on <= as_of`) and latest `secondary_reports` row (`reported_on <= as_of`). Both `ad_71` (`$488.52 / 96 = $5.08875`, `24/312 = 7.69% <= 10%`) and `ad_72` (`$488.52 / 96 = $5.08875`, `24/300 = 8.00% <= 10%`) pass the numeric secondary ceiling.
3. **Multimodal & Placement Clearance (`creative.py`)**: `Placement approval requires the shipped creative to use Parbhani participating parlour wording and storefront creative.` CLIP image-text similarity plus copy/media token overlap scores `ad_72` (`3.249`) above `ad_71` (`1.274`) across all eligible scopes in the case. (During our audit, we fixed a bug where `creative.py` scored per-scope, which previously let single-ad scopes tie at `cleared=True` and wrongly funded `ad_71` in Nashik.)
4. **Constrained Optimization (`allocator.py`)**: HiGHS MILP (`integrality=1` in integer cents) allocates `\$150.00` to `ad_72` in `scope_1297` (Parbhani) with `\$0.00` unallocated.
5. **Independent Verification & Replay (`evaluation/main.py`, `evaluation/audit.py`, `replay.py`)**: A separate SQL read path (`snapshot`) recomputes all counts, checks citation membership, verifies budget reconciliation, and tests all alternative spend permutations.

### Walkthrough B — Pending Report & Worst-Case Cohort (`case_642` vs `case_643`)
1. Both `case_642` and `case_643` evaluate Stripe's Spanish vs English Payment Link ads (`ad_191` vs `ad_107`) under a `<= 2%` `live_mode_misrouting_rate` ceiling.
2. At cutoff, `ad_191`'s `secondary_reports` row is `pending` (`numerator=null`, `denominator=100`, `settles_on=2026-10-26`), while the request specifies 98 adjudicated checkouts in the fixed 100-checkout cohort (`2` unresolved, each adding at most `1` misroute).
3. `evidence.py` computes `best_pct = 100 * low / 100` and `worst_pct = 100 * (low + 100 - 98) / 100`:
   - `case_642` (`0` misroutes among `98`): `best_pct = 0.0%`, `worst_pct = 2.0% <= 2.0%` -> `meets_limit = True`, allocates `\$140` to cheaper `ad_191` (`$4.025`/checkout vs `$8.05`).
   - `case_643` (`1` misroute among `98`): `best_pct = 1.0%`, `worst_pct = 3.0% > 2.0%` -> `meets_limit = False`, blocks `ad_191` and allocates `\$140` to `ad_107` (`1/101 = 0.99% <= 2.0%`).
4. Note that the underlying `secondary` report `status` stays `"pending"` rather than `"confirmed"` or measured `0`.

### Walkthrough C — Modifying a Constraint & Explaining the Decision Shift
In an interview, if asked *"What happens if a constraint tightens?"*, we can demonstrate directly with `counterfactual.py` + `case_642` / `case_452`:
1. **Tightening a worst-case cohort outcome (like changing `0` misroutes in `case_642` to `1` misroute in `case_643`)**: `ad_191` (`98` settled of `100`, limit `<= 2.0%`) jumps from `worst_pct = 2.0%` (feasible) to `worst_pct = 3.0% > 2.0%`. Both `allocator.py` and the counterfactual sensitivity check immediately disqualify `ad_191` and shift the entire `\$140` budget to the safer fallback `ad_107` (`1/101 = 0.99%`), changing `decision_stability` cleanly.
2. **Tightening secondary threshold (`stricter_secondary_1pp`) or dropping the top ad (`drop_top_ad`)**: Across the 500 scored cases, `counterfactual.analyze()` classifies `371` decisions as `stable`, `64` as `single_event_sensitive`, `43` as `pending_dependent`, and `22` as `near_threshold`. When a binding ad sits near its secondary limit (e.g. `1` additional adverse event flips feasibility) or depends on remaining capacity, tightening the threshold reallocates spend to the next highest feasible ad (`runner_up`) or leaves budget unallocated rather than violating the guardrail.
3. **Adding an unannounced effective cap (`"combined cap of $1,000 for ad_1 and ad_2"` with comma formatting or `"joint spending limit"`)**: After Turn-2 generalization fixes in `planning.terms()` and `evaluation/audit.py`, HiGHS MILP couples those ads cleanly under the shared cent cap and shifts surplus dollars to eligible uncovered placements.

---

## 26 Technical Interview Questions & Grounded Answers

### 1. Project Architecture
**Q: Walk me through the end-to-end architecture of BenX CampaignIQ.**  
**A:** The system runs a six-stage pipeline in `code/`:
1. **Planning & Adaptive Complexity Routing (`models.py`, `planning.py`)**: `planning.assess_complexity()` classifies each request as `routine` (`149` scored cases) or `complex` (`351` scored cases). `terms()` parses contract clauses (minimum outcomes, comma-formatted shared/joint caps, block/bundle constraints, `/arm` or `/unit` pricing); on `complex` cases, `Planner` and `investigate()` run constrained FLAN-T5 trie decoding to choose follow-up checks, while `routine` cases skip unnecessary FLAN decodes.
2. **Evidence Retrieval (`evidence.py`)**: Attaches all 8 SQLite databases read-only (`?mode=ro`, `pragma query_only=1`), filters by `case_id`, `campaign_id`, and `as_of`, and pools compatible delivery-level primary and secondary counts (with cached `peer_ads()` lookups).
3. **Multimodal Creative Inspection (`creative.py`, `observations.json`)**: `Inspector` caches file SHA-256 + video duration per file stat (`file_meta`), skips opening `VideoCapture` when all timestamps are cached (`2,180 / 2,648` = `82.3%` CLIP cache hits on the 500-case run), runs CLIP ViT-B/32 ONNX embeddings inside `video_segment_metrics` windows, combines visual similarity with copy/metadata/CTA/language/brightness rules, and assigns placement `cleared` flags.
4. **Constrained Optimization & Counterfactual Simulation (`allocator.py`, `counterfactual.py`)**: Solves an integer-cent MILP via `scipy.optimize.linprog(..., method="highs", integrality=1)` (or exact enumeration for indivisible blocks and overlapping bundle/standalone packages). `counterfactual.analyze()` then runs 5 what-if perturbations (`drop_top_ad`, `budget_minus_25`, `budget_plus_25`, `yield_minus_10pct`, `stricter_secondary_1pp`), identifies the binding constraint, and classifies sensitivity (`stable`, `near_threshold`, `pending_dependent`, `single_event_sensitive`).
5. **Comparison & Creative Testing (`comparison.py`, `agent.py`)**: Reconstructs completed A/B tests using both arms and assignment audits, and designs single-variable follow-up experiments or creative briefs keeping test spend separate from rollout `allocations_json`.
6. **Independent Challenger, Evaluator & Replay (`challenger.py`, `evaluation/audit.py`, `evaluation/main.py`, `replay.py`)**: `challenger.challenge_plan()` independently checks SQL coverage, future leakage, missed outcome/secondary reports, dominating allocation swaps, video timestamp grounding, fixed booking integrity, and multivariate caveats. `evaluation/main.py` re-queries SQLite via `snapshot()`, enforces evidence-to-claim provenance and timestamp bounds, categorizes faults across 6 categories, and `replay.py` verifies permutation optimality.

### 2. Model Selection
**Q: What models did you choose and why didn't you use a large cloud LLM or a 0.5B–7B local causal LM?**  
**A:** We used quantized `Xenova/flan-t5-small` (encoder-decoder) and quantized `Xenova/clip-vit-base-patch32` (vision + text) on local CPU ONNX Runtime. We benchmarked `Qwen2.5-0.5B-Instruct` Q4 against `flan-t5-small` on the 37 sample requests (`code/router_benchmark.py`, `code/AUDIT.md`): Qwen took `16.30s` with `0` true positives and `7` false negatives on A/B test detection, whereas `flan-t5-small` took `0.59s` with `7` true positives (all 7 proposals caught, though 29 false positives). Because neither binary classifier is reliable enough to govern financial or experimental gates alone, we paired `flan-t5-small` constrained trie decoding with deterministic contract parsing (`terms()`) and deterministic SQL/MILP math.

### 3. Why FLAN-T5 and CLIP Specifically?
**Q: Why are FLAN-T5-small and CLIP ViT-B/32 a good architectural fit here?**  
**A:** FLAN-T5-small's encoder-decoder architecture runs in milliseconds on CPU (~92 MB quantized ONNX total for encoder+decoder) and supports exact constrained trie decoding (`planning.decode`), guaranteeing outputs are valid executable tool names or copy-edit options with zero syntax errors or hallucinated JSON. CLIP ViT-B/32 (~150 MB quantized vision+text ONNX) embeds both arbitrary images/video frames and natural-language placement requirements into a shared normalized cosine space, providing content-based visual signals cached by `(sha256, timestamp_ms, pipeline_version)`.

### 4. Local Inference Advantages
**Q: What are the practical advantages of 100% local ONNX Runtime inference?**  
**A:** (1) **Zero inference API cost** (`\$0.00` across all 500 scored requests, 1,595 calls); (2) **Deterministic reproducibility** on fixed weights verified by `code/models.sha256` (`6/6` SHA-256 checks); (3) **No rate limits, network flakiness, or prompt-leakage risks** during batch execution (`1m15s` for all 500 cases on CPU with `THREADS=2`); (4) **Offline verifiability** by competition evaluators once weights are downloaded.

### 5. Evidence Retrieval & Schema Relationships
**Q: How do you ensure each decision retrieves only valid records for the right case, campaign, and scope?**  
**A:** `Evidence.collect` joins `case_scopes` → `delivery_report` (on `scope_id`) → `ads` (on `ad_id`) requiring `case_id = r["case_id"]` and `campaign_id = r["campaign_id"]`. Named `delivery_XX` extracts in the prompt are allowed only when `s.case_id IS NULL` and `a.campaign_id = r["campaign_id"]` (never from another client's case). Peer brand creatives (`ad_source = 'peer'`) are queried strictly within `r["campaign_id"]` and never mixed into client `decision_metrics_json` or `allocations_json`.

### 6. Temporal Data Leakage
**Q: How do you prevent future evidence from leaking into historical decisions?**  
**A:** Every table is filtered by `r["as_of"]`:
- `delivery_report.delivery_date <= as_of`
- `outcome_reports.reported_on <= as_of`, `secondary_reports.reported_on <= as_of`, `ab_tests.reported_on <= as_of`, `video_segment_metrics.reported_on <= as_of`
- `ad_limits`: BOTH `reported_on <= as_of` AND `effective_on <= as_of`, ordered by `effective_on DESC, reported_on DESC` (ignoring future "Next-cycle finance revisions" like `case_518`/`case_626`).
- Shared caps in `terms()` similarly ignore clauses whose effective date exceeds `as_of`.
We verified zero leakage across all 500 requests (`test_cutoff`) and with a future-report mutation test (`reported_on="2099-01-01"`).

### 7. Snapshot Deduplication & Operational Exports
**Q: How do you avoid double-counting cumulative snapshots or mixing operational dashboard exports?**  
**A:** `outcome_reports` and `secondary_reports` can have multiple snapshots per `(delivery_id, event)` or `(delivery_id, metric)`. Both `evidence.py` and `evaluation/audit.py` select `ORDER BY reported_on DESC LIMIT 1` per delivery (after filtering `stage='outcome'` and excluding `"operational"` in `measurement_definition`). We never sum multiple snapshots of the same delivery.

### 8. Metric Formulas & Pooling
**Q: How are primary and secondary metrics computed when an `(ad_id, scope_id)` pair has multiple deliveries?**  
**A:** Counts are summed BEFORE dividing (`evidence.metrics`):
- `spend_usd = round(sum(spend_usd), 2)`, `n = sum(outcome.count)` (or `None` if any delivery's outcome count is `None`).
- `cost_per_outcome = spend_usd / n` (if `n > 0`, else `None`).
- `max_confirmed_outcomes = n`.
- `net_value = n * unit_contribution - spend_usd`, where `unit_contribution = max(signed_ad_limit_contribution or request_per_ad_price or outcome_value_usd) - incentive_cost_usd`.
- Secondary rate = `100 * sum(numerator) / sum(denominator)`, computed ONLY if all deliveries have non-null numerators, positive total denominator, and identical `window_days`.

### 9. Dual Secondary Safety Checks
**Q: What happens when a request enforces a second safety metric in addition to `secondary_metric`?**  
**A:** During our audit of `secondary_reports.sqlite`, we found 10 cases with two distinct metrics per delivery (e.g. `case_382`, `case_429` enforcing both `first_attempt_assigned_test_link_share >= 94/95%` and `"zero live-mode misroutes"`). We updated `evidence.py`, `allocator.py`, `agent.py`, and `evaluation/main.py` so that when `"zero live-mode misroutes"` is required, `live_mode_misrouting_rate` is independently verified to be settled with `numerator == 0` and cited in `evidence_refs_json`.

### 10. Pending Reports vs Measured Zero
**Q: How do you distinguish a pending report from a measured zero?**  
**A:** If any delivery has `settles_on` populated (with `count=None` or `numerator=None`), `status` is `"pending"` and the metric value is JSON `null`. If a report settled with `count=0`, `status` is `"confirmed"` (`0` for `max_confirmed_outcomes`, `null`/`unavailable` for `cost_per_outcome` due to division by zero). In both cases (`0` outcomes or `pending`), `allocator.py` withholds spend (`[]`), except when a fixed-cohort worst-case rule explicitly certifies admissibility (`case_642`).

### 11. Budget Optimization
**Q: How does the budget optimizer work and why did you upgrade it to always use MILP?**  
**A:** For divisible placements, `allocator.optimize` maximizes qualifying yield (or net value per dollar) in integer cents via `scipy.optimize.linprog(..., method="highs", integrality=1)` subject to: total budget (`round(budget * 100)`), per-scope `max_spend_usd`, per-`(scope, ad)` `ad_limits.max_spend_usd`, `remaining_capacity * cost / n` (checked in exact integer-cent arithmetic), and any effective overlapping shared ad caps. Using `integrality=1` unconditionally (rather than only when `len(caps) > 1`) prevents fractional-cent LP solutions where `round()` could overshoot a cap by 1 cent.

### 12. Mathematical Constraints: Indivisible Blocks & Overlapping Packages
**Q: How do you handle fixed indivisible blocks and overlapping bundle vs standalone contracts?**  
**A:**
- **Indivisible blocks** (`"complete block"`, `"full-budget"`): Cannot be prorated. Each candidate is valid only if its full `cap <= min(budget, scope_cap)` and `remaining_capacity` covers the whole block; we pick the single block maximizing whole projected outcomes (`floor(cap * n / cost)`) or projected net value (`> 0`).
- **Overlapping packages** (`"fixed booking options"`, e.g. `case_293`, `case_442`): `allocator.packages()` enumerates all feasible subsets of standalone contracts vs the mutually exclusive bundle, checks budget, scope/ad caps, portfolio-level secondary ceiling (`sum(uninstalls)/sum(installs)`), and any per-market secondary ceiling (`12%` in `case_442`), and selects the feasible option with highest total projected outcomes/net value.

### 13. Portfolio vs Individual Secondary Restrictions
**Q: How do you distinguish portfolio-level vs local secondary limits?**  
**A:** In `case_293`, the 10% uninstall ceiling is portfolio-wide (`2/30 = 6.67% <= 10%`), allowing the two-market bundle (`1/12` in Seattle + `1/18` in Boston). In `case_442`, the prompt adds `"a 12% uninstall cap in every funded market"`. `allocator.packages()` and `evaluation/main.py` check both the portfolio aggregate and each individual market inside the bundle; if any market breaches the local ceiling, that option is rejected.

### 14. A/B Comparisons & Multivariate Attribution
**Q: How does the agent analyze completed A/B comparisons?**  
**A:** `comparison.completed()` groups `ab_tests` by `comparison_id` (requiring >=2 arms), compares actual `ad_copy`, `cta`, `media_path`, `audience`, `channel`, `region`, `language`, `video_segment_metrics` windows, and spend across arms, and flags assignment contamination (`overlap`/`expansion`) when present. If multiple elements changed (`len(varied) > 1`), it explicitly refuses to credit one element (`"Compare complete packages only."`), and keeps distinct delivery populations separate rather than pooling contaminated cohorts.

### 15. Proposed Experiments, Cost & Timing
**Q: How are proposed A/B tests separated from current rollout spend and checked for feasibility?**  
**A:** Proposed tests go into `comparisons_json` (`status="proposed"`, `comparison_id=null`) and NEVER enter `allocations_json`; `unallocated_budget_usd` is computed from rollout `allocations_json` alone. `comparison.feasibility()` calculates `estimated_cost_usd = 2 * per_arm_usd + setup_usd`, compares it against `available_for_test_usd = unallocated_budget_usd`, and when `"day zero"` / delivery rates / deadlines are specified, computes `delivery_days = ceil(sample_per_arm / daily_rate)` + `2` reporting days to verify `fits_sample`, `fits_budget`, and `fits_deadline`.

### 16. Multimodal Creative Analysis & Visual Clearance
**Q: How does `creative.py` inspect images and videos, and what multi-scope bug did your audit fix?**  
**A:** `creative.py` verifies media paths stay within `dataset/media/`, hashes file bytes (SHA-256), samples video frames strictly inside the delivered `video_segment_metrics` window (or video duration), runs CLIP ViT-B/32 vision+text similarity, and combines CLIP scores with copy/media token overlap, CTA match, script detection (`Telugu` Unicode block), gallery vs single-image checks, brightness for dark/light SKU hero renders, and duration bounds (`<= 4s`). During our audit, we discovered that `creative.review()` originally scored `max(scores)` *within each `scope_id`*, which caused multi-scope `"Placement approval requires..."` requests (`case_452`, `case_595`) to mark single-ad scopes `cleared=True` regardless of match—wrongly funding Nashik `ad_71` instead of Parbhani `ad_72` in `case_452`. Scoring `rule` globally across all eligible scopes fixed `case_452` immediately.

### 17. Media Observations Integrity (`observations.json`)
**Q: What is in `code/observations.json` and how do you verify it isn't leaking labels or cheating?**  
**A:** `code/observations.json` is a 36-asset visual index keyed by media SHA-256 and millisecond timestamp containing strictly factual descriptions of what is visible in the frame (e.g., `"Pickup time selector showing ASAP in 3–6 mins"` at `5002 ms`). It contains zero case IDs, zero allocations, zero verdicts, and zero labels. We programmatically verified all 36 hashes match files in `dataset/media/`, all video timestamps are strictly inside actual video durations, `creative.py` exposes video observations only when `segment_start_ms <= ms < segment_end_ms`, and we visually inspected extracted frames and peer images (`hersheys`, `starbucks`, `github`, `ford-pro-uk`, `renault`, `gong-cha-vietnam`) directly.

### 18. Video Segment Attrition & Causality
**Q: Why shouldn't higher CTA click rate in a later video segment be treated as causal proof?**  
**A:** Viewers who stay until `4000–7800 ms` (`29/549` clicks) are a self-selected survivor subset compared to all `980` viewers at the opening (`7/980`). `creative_test()` and `planning.investigate()` treat segment engagement strictly as an exploratory hypothesis (`"subject to viewer attrition"`) and propose a randomized equal-spend test of opening with that scene before reallocating rollout budget.

### 19. Peer Ads & New Creative Briefs
**Q: How do you handle peer creatives and requests for new creative briefs?**  
**A:** Peer creatives (`ad_source='peer'`) are never treated as equivalent benchmarks when audience, offer mix, or measurement definitions differ. During our audit we found `planning.py` skipped peer lookup if `"peer"` wasn't literally in the question (`case_275`, naming `"Ford Pro UK"`) or if a client `delivery_XX` also appeared (`case_190`/`case_193`, naming `"Gong cha Vietnam"` + client `delivery_2071`). Fixing peer brand matching and adding grounded `ad_variant_id: null` creative briefs in `agent.py` (describing scene, copy, and CTA inspired by inspected peer/client creatives) resolved `case_275` and cited `ad_105` in `case_190`/`case_193`.

### 20. Evaluator Independence & Mutation Testing
**Q: How do you know the evaluator isn't just repeating the agent's own mistakes?**  
**A:** `evaluation/audit.py` and `evaluation/main.py` use an independent `snapshot()` SQL path and `Decimal`/exact checks—never calling `Evidence.collect`, `metrics()`, or `allocator.optimize()`. Beyond fixing `100 * (bad + denom - adj) / denom` and dual-metric checks, we added explicit evidence-to-claim provenance checks (`evidence claim mismatch`), video playback window checks (`creative timestamp`), and 6 separated failure categories (`structural_validity`, `mathematical_correctness`, `evidence_correctness`, `semantic_completeness`, `creative_grounding`, `decision_feasibility`), verified across 17 tests in `code/test_agent.py` plus 24 paraphrase, mutation, and evaluator fault-injection tests in `code/test_adversarial.py` (which caught 4 real weaknesses on the baseline before our Turn-2 fixes).

### 21. Self-Correction Mechanism
**Q: How does self-correction work and how do you avoid silent failures?**  
**A:** In `code/main.py`, `repair()` runs at most once when `evaluation.main.check()` returns errors: an isolated `"budget"` rounding discrepancy reconciles `unallocated_budget_usd` if non-negative and no test cost depends on it; recognized retrieval/metric/evidence/comparison faults trigger `snapshot(r, verifier)` and `agent.run(r, recovered=recovered)` (tested via mock corruption in `test_independent_snapshot_and_repair`). Crucially, `check()` runs *again* after repair, and any remaining errors stay recorded in `evaluation/evaluation.md` and `traces/run.jsonl` rather than being hidden.

### 22. Model Benchmarking & Evaluation Metrics
**Q: What benchmarks and tests validate the final submission?**  
**A:**
- `code/test_agent.py`: **17/17 tests passed** in `35.373s` (`OK`).
- `code/test_adversarial.py`: **24/24 tests passed** in `14.908s` (`OK`, up from `16/20` on the pre-upgrade baseline).
- `code/main.py --sample` & `code/benchmark.py`: **37/37 exact sample allocations**, **270/270 primary**, **270/270 secondary** (0 extra pairs), **9/9 comparison content checks**, **7/7 creative content checks**.
- `code/main.py` (500 scored requests): **500/500 PASS** (`500/500` Challenger PASS, `0` errors across all 6 failure categories) in `1m37.013s`.
- `code/replay.py`: **500/500 verified** (`478 divisible`, `20 block`, `2 package`) in `2.357s`.
- Note on honesty: passing the 37-case regression set and our internal verifier does **not** certify the private leaderboard score or full semantic optimality of free-text rationales.

### 23. Token Usage & Cost Efficiency
**Q: What were the exact model calls, token counts, and costs on the final 500-request run?**  
**A:** From `code/evaluation/usage_report.md` (final 500-request run, excluding sample runs and downloads):
- `Xenova/flan-t5-small` (quantized ONNX): `792` logical calls (down `27.3%` from `1,090` baseline), `115,437` input tokens, `1,615` constrained output tokens (`117,052` total).
- `Xenova/clip-vit-base-patch32` (quantized ONNX): `218` text calls (`4,328` input tokens) + `250` uncached vision calls (`2,180 / 2,648` = `82.3%` cache hit rate).
- **Overall**: `1,260` calls, `121,380` tokens (`242.760`/request, down `23.2%` from `315.904`/request), **USD 0.00 inference API cost** (`\$0.00`/request) because inference runs locally on CPU.

### 24. Generalization & Paraphrase Resilience
**Q: How well does the system generalize beyond the 37 sample requests, and where is it still brittle?**  
**A:** Across 500 scored requests (463 unseen during sample benchmarking) plus our 24-test adversarial suite, we eliminated 4 genuine baseline weaknesses: comma-formatted currency (`$1,000`), `/arm` & `/unit` test-cost/margin wording, alternative shared/joint cap & minimum-outcome phrasing, and silent evaluator acceptance of valid IDs paired with false numeric claims. Remaining phrasing dependencies live in regex parsers for quoted test timelines (`"day zero"`), fixed bundle sentences (`"fixed booking options"`), and worst-case cohort phrasing (`"X misroutes among the Y"`).

### 25. Known Limitations
**Q: What are the honest technical limitations of this solution?**  
**A:** (1) Linear historical yield (`outcomes / spend`) ignores diminishing returns and saturation; (2) No general OCR or ASR/audio track transcription—video/image semantics rely on CLIP, copy/metadata, and the 36-asset `observations.json` index; (3) Fixed bundle/timeline parsers target the supplied contract wording rather than arbitrary prose; (4) `replay.py` checks permutation optimality per case, which scales factorially only because candidate sets per case are small; (5) In Turn 2 we saw `27.3%` fewer FLAN calls via adaptive routing, which is verified not to change any allocations, metrics, comparisons, or creative recommendations on the 500 scored requests, though `evidence_refs_json` omits unused video/image frame notes on 81 `routine` cases that have no creative recommendations.

### 26. How OpenAI Codex and Google Antigravity Were Used
**Q: How were AI coding assistants used during development, and what did you verify yourself?**  
**A:** OpenAI Codex implemented the initial local FLAN-T5/CLIP pipeline, SQLite retrieval, HiGHS optimizer, independent SQL evaluator, initial 13 unit tests, and initial `observations.json`. Google Antigravity then performed two full engineering passes: (1) an independent audit across all 500 scored requests, fixing 6 initial defects (`case_452` multi-scope clearance, `case_275` & `case_190`/`case_193` named peer/new-brief handling, dual secondary checks, non-100 denominator evaluator math, unconditional integer-cent MILP, `"single creative edit"` follow-ups), and (2) the competitive upgrade adding `test_adversarial.py`, `counterfactual.py`, `challenger.py`, adaptive routing, CLIP/file-metadata caching, and provenance/failure-category evaluation—reducing tokens by `23.2%` with `0` decision regressions. I understand every stage of the pipeline and can trace any `case_id` from SQLite records through the allocator, challenger, and independent verifier.
