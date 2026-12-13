# BenX CampaignIQ interview notes

## Explain the decision in one minute

CampaignIQ answers three questions. Which outcomes had settled by the decision date? Which placements satisfy the client’s rules? Where does the next dollar have the highest expected value? A local FLAN-T5 model selects follow-up checks from actions supported by the retrieved evidence. Python calculates the metrics and a constrained optimizer assigns spend. CLIP compares the actual creative assets with placement requirements. A separate SQL path rebuilds each case and checks the result. I can trace a recommendation back to the delivery, report, approval and creative that support it.

## Explain a difficult decision

For a routing audit, 98 of 100 checkouts were resolved. Two remained open. With zero known misroutes, even two additional failures would meet the client’s inclusive 2% ceiling. With one known misroute, the worst case becomes 3%. The client expressly required this worst-case test. The underlying report stays pending in both cases. This is why a pending result can sometimes support a decision without being counted as a measured zero.

## Explain the video evidence

At 5.002 seconds, the pickup selector shows the ASAP option. At 5.9 seconds it also shows scheduled times. The later segment had 29 CTA clicks from 549 starts, compared with 7 from 980 at the opening. Viewers remaining later may be more interested already. The appropriate follow-up is a randomized opening edit with the same audience, copy and offer. Judge it on cost per fulfilled order and the uninstall ceiling after settlement.

## Walk through one case

1. Start with the brief and request. Trace case → scope → delivery → ad and report IDs. Verify the audience, date, eligibility and latest effective cap. Treat a peer as possible inspiration and check comparability separately.
2. Use only published snapshots by the cutoff. Select the latest matching settled or pending snapshot. Exclude operational exports from signed reconciliation. Avoid adding cumulative snapshots. A measured zero is different from a pending count.
3. Cost per outcome is spend divided by qualified count. Net is qualified count times contribution after incentives less media. For a rate, pool compatible numerators and denominators separately. One more adverse event shows how sensitive a decision is to the next review.
4. Compare delivered variants, including caption, CTA, playback interval and assignment audit. If several features changed, describe the whole package. Design a single-change randomized follow-up and keep its price separate from today's rollout.
5. For ordinary spend, maximize historical outcomes or contribution per dollar within the budget, scope and ad constraints. Fixed blocks use whole projected outcomes. Overlapping options need enumeration. In the signed two-market exercise, both standalone bookings together produce 20 orders and 4/40 uninstalls. The additional local ceiling rules out the 3/20 market, so the alternative bundle produces 17 orders with 2/30 combined uninstalls.
6. A separate SQL implementation checks arithmetic, eligibility and evidence. An isolated balance error triggers reconciliation. Recognized evidence faults trigger one recovery from the alternate SQL snapshot. Unsupported failures remain visible.

## Evidence to quote

Thirteen test methods passed, including a deliberately corrupted retrieval result. All 37 allocations and 540 metric checks matched the worked examples. The original allocation baseline also matched all 37. The content rubric improved from 2/9 to 9/9 comparisons and 1/7 to 7/7 creative checks. The samples were used during development. See AUDIT.md for the scope of these checks and the Qwen comparison.

The final scored costs and call counts are in evaluation/usage_report.md in the generated archive. The local models incur no external inference charges. One FLAN call can involve several decoding steps. Feature extraction from images uses CLIP and timestamped visual descriptions reviewed during development. Content hashes bind each description to the inspected asset.

## Be candid about limitations

Codex implemented the code, analyzed schema and media, ran tests, investigated mismatches and packaged results. I would demonstrate the system by tracing one decision and changing one constraint. I would avoid claiming independent human review of each decision. FLAN-T5 selects from bounded options. Creative judgments combine CLIP, words, metadata and image statistics. There is no general OCR or audio analysis. Price and timing extraction depend on phrasing. Constant marginal yield ignores saturation. The automated checks cannot prove that each allocation is optimal or that every creative explanation is correct.
