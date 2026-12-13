# BenX CampaignIQ interview notes

## Explain the decision in one minute

I used a small local language model to classify the request and select a creative edit when the brief leaves it open. I kept numerical decisions in a constrained solver. That lets me explain a booking in terms of specific delivery IDs, outcomes, service limits and authorized dollars. CLIP ranks images and decoded frames for placement relevance. It can make mistakes with small text and similar scenes.

## Walk through one case

1. Start with the brief and request. Trace case → scope → delivery → ad and report IDs. Verify the audience, date, eligibility and latest effective cap. Treat a peer as possible inspiration and check comparability separately.
2. Use only published snapshots by the cutoff. Select the latest matching settled or pending snapshot. Exclude operational exports from signed reconciliation. Avoid adding cumulative snapshots. A measured zero is different from a pending count.
3. Cost per outcome is spend divided by qualified count. Net is qualified count times contribution after incentives less media. For a rate, pool compatible numerators and denominators separately. One more adverse event shows how sensitive a decision is to the next review.
4. Compare delivered variants, including caption, CTA, playback interval and assignment audit. If several features changed, describe the whole package. Design a single-change randomized follow-up and keep its price separate from today's rollout.
5. For ordinary spend, maximize historical outcomes or contribution per dollar within the budget, scope and ad constraints. Fixed blocks use whole projected outcomes. Overlapping options need enumeration. In the signed two-market exercise, both standalone bookings together produce 20 orders and 4/40 uninstalls. The additional local ceiling rules out the 3/20 market, so the alternative bundle produces 17 orders with 2/30 combined uninstalls.
6. A second database connection checks the arithmetic, eligibility and evidence. On failure, retrieve again and re-run once. Repeated errors remain visible. Shared extraction logic is a source of correlated mistakes.

## Evidence to quote

Eight test methods passed. All 37 sample allocations matched by ad, scope and amount. All 270 primary and 270 secondary values matched within 0.0051 and statuses agreed. All sample rows agreed on whether creative, comparison and reference arrays were populated. Those checks do not grade text quality. The initial allocation baseline also got 37/37, so there is no measured allocation gain to claim. Creative and comparison presence improved from 33/37 to 37/37 after separating experiment requests from stress tests and test-mode checkouts.

The final run produced 500 plans. Three held all funds. All 500 passed internal checks. No private scoring result is available. The local run used 607 FLAN-T5 calls and 497 CLIP calls, totaling 86,571 text tokens. Inference API fees were zero. Local compute and development costs are separate.

## Be candid about limitations

Codex implemented the code, analyzed schema and media, ran tests, investigated mismatches and packaged results. I would demonstrate the system by tracing one decision and changing one constraint. I would avoid claiming independent human review of each decision. FLAN-T5 selects from bounded options. Creative judgments combine CLIP, words, metadata and image statistics. There is no general OCR or audio analysis. Price and timing extraction depend on phrasing. Constant marginal yield ignores saturation. The automated checks cannot prove that each allocation is optimal or that every creative explanation is correct.
