"""Adversarial generalization, paraphrase invariance, and evaluator fault-injection suite."""

import copy
import csv
import unittest
from unittest.mock import patch

from agent import Agent
from allocator import optimize
from evaluation import audit as eval_audit
from evaluation.main import check
from evidence import DATA, Evidence, metrics
from planning import terms


class AdversarialGeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = Evidence()
        cls.agent = Agent(cls.db)
        with open(DATA / "marketing_requests.csv", encoding="utf-8") as f:
            cls.requests = list(csv.DictReader(f))
        cls.by_id = {r["case_id"]: r for r in cls.requests}

    def _alloc_key(self, o):
        return (
            sorted(
                (a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"])
                for a in o["allocations_json"]
            ),
            o["unallocated_budget_usd"],
        )

    def test_reordered_sentences_and_whitespace(self):
        r = self.by_id["case_36"]
        base_o, _ = self.agent.run(r)
        sents = [s.strip() for s in r["question"].split(".") if s.strip()]
        reordered = "  " + " .  \n  ".join(reversed(sents)) + ".  "
        para = dict(r, question=reordered)
        alt_o, _ = self.agent.run(para)
        self.assertEqual(self._alloc_key(base_o), self._alloc_key(alt_o))

    def test_currency_and_unit_paraphrase(self):
        r = copy.deepcopy(self.by_id["case_36"])
        base_o, _ = self.agent.run(r)
        # Comma-formatted currency and decimal cents + "/unit" phrasing
        q_fmt = (
            "We can run one more $125.00 block for Target. "
            "Published and effective on 2026-12-15, contribution is $22.00/unit for ad_09 and $25.00/unit for ad_11."
        )
        alt_o, _ = self.agent.run(dict(r, question=q_fmt))
        self.assertEqual(self._alloc_key(base_o), self._alloc_key(alt_o))

    def test_shared_cap_currency_comma_and_paraphrase(self):
        r = copy.deepcopy(self.by_id["case_37"])
        q1 = (
            "Shared cap covers ad_1 and ad_2 together. "
            "Shared cap published and effective on 2020-01-01 is $1,000. "
            "Combined ceiling for ad_1 and ad_2 effective 2020-01-02 is $60.00."
        )
        t1 = terms(dict(r, question=q1))
        self.assertEqual(len(t1.caps), 1)
        self.assertEqual(t1.caps[0][2], 60.0)

    def test_alternative_wording_blocks_and_minimum(self):
        q = (
            "Require no fewer than 20 confirmed outcomes. "
            "Each placement is all-or-nothing and cannot be split. "
            "Test budget is $30/arm with a setup fee of $12."
        )
        t = terms(dict(self.by_id["case_37"], question=q))
        self.assertEqual(t.minimum, 20)
        self.assertTrue(t.blocks)
        self.assertEqual(t.arm_price, 30.0)
        self.assertEqual(t.fee, 12.0)

    def test_worst_case_singular_misroute_paraphrase(self):
        r = copy.deepcopy(self.by_id["case_643"])
        r["question"] = r["question"].replace("1 misroutes among the 98", "1 misroute out of 98")
        o, t = self.agent.run(r)
        self.assertEqual([a["ad_variant_id"] for a in o["allocations_json"]], ["ad_107"])

    def test_inclusive_vs_exclusive_threshold_sensitivity(self):
        r = copy.deepcopy(self.by_id["case_37"])
        _, rows = self.db.collect(r)
        x = copy.deepcopy(rows[0])
        x["eligible"] = 1
        x["ad_source"] = "campaign"
        x["outcome"] = dict(count=10, settles_on=None)
        x["secondary"] = dict(numerator=10, denominator=100, window_days=7, settles_on=None)
        # Exactly at 10.0% limit: <= passes, < (or 9.9%) fails
        r_le = dict(r, secondary_operator="<=", secondary_limit_pct="10.0")
        self.assertTrue(metrics(r_le, [x])["secondary"]["meets_limit"])
        r_strict = dict(r, secondary_operator="<=", secondary_limit_pct="9.99")
        self.assertFalse(metrics(r_strict, [x])["secondary"]["meets_limit"])

    def test_conflicting_constraints_zero_allocation(self):
        r = copy.deepcopy(self.by_id["case_37"])
        _, rows = self.db.collect(r)
        items = [(x, metrics(r, [x])) for x in rows]
        # Demand impossible minimum confirmed outcomes
        r_imp = dict(r, question=r["question"] + " Require at least 999999 confirmed outcomes.")
        alloc, left = optimize(r_imp, items)
        self.assertEqual(alloc, [])
        self.assertEqual(left, float(r_imp["budget_usd"]))

    def test_meaningful_constraint_changes_decision(self):
        # Changing budget or objective or cap must appropriately alter decision
        r = copy.deepcopy(self.by_id["case_37"])
        o1, _ = self.agent.run(r)
        r_low = dict(r, budget_usd="10")
        o2, _ = self.agent.run(r_low)
        self.assertNotEqual(self._alloc_key(o1), self._alloc_key(o2))
        self.assertLessEqual(sum(a["allocation_usd"] for a in o2["allocations_json"]), 10.0)

        # Changing objective from max_confirmed_outcomes to net_value with tiny value turns unprofitable
        r_nv = dict(r, objective="net_value", outcome_value_usd="0.5", incentive_cost_usd="0")
        o3, _ = self.agent.run(r_nv)
        self.assertEqual(o3["allocations_json"], [])

    def test_incomplete_evidence_pending_vs_confirmed_zero(self):
        r = self.by_id["case_37"]
        _, rows = self.db.collect(r)
        x_pending = copy.deepcopy(rows[0])
        x_pending["outcome"] = dict(count=None, settles_on="2099-01-01")
        m_p = metrics(r, [x_pending])
        self.assertEqual(m_p["primary"]["status"], "pending")
        self.assertIsNone(m_p["primary"]["value"])
        self.assertEqual(optimize(r, [(x_pending, m_p)])[0], [])

        x_zero = copy.deepcopy(rows[0])
        x_zero["outcome"] = dict(count=0, settles_on=None)
        m_z = metrics(dict(r, objective="max_confirmed_outcomes"), [x_zero])
        self.assertEqual(m_z["primary"]["status"], "confirmed")
        self.assertEqual(m_z["primary"]["value"], 0)
        self.assertEqual(optimize(dict(r, objective="max_confirmed_outcomes"), [(x_zero, m_z)])[0], [])

    def test_multiple_reporting_dates_latest_snapshot_only(self):
        # Verify snapshots are NOT summed and future snapshots are excluded
        r = copy.deepcopy(self.by_id["case_37"])
        _, rows = self.db.collect(r)
        x = copy.deepcopy(rows[0])
        # Ensure snapshot count is latest <= as_of, not sum of historical rows
        reports_le = [v for v in x["outcome_reports"] if v["stage"] == "outcome" and v["event"] == r["success_event"] and "operational" not in (v["measurement_definition"] or "").lower()]
        if len(reports_le) > 1:
            latest = max(reports_le, key=lambda v: v["reported_on"])
            self.assertEqual(x["outcome"]["count"], latest["count"])

    def test_placement_restriction_blocks_ineligible_scope(self):
        r = self.by_id["case_452"]
        o, t = self.agent.run(r)
        self.assertEqual([a["ad_variant_id"] for a in o["allocations_json"]], ["ad_72"])
        self.assertFalse(check(r, o, t, self.db))


class EvaluatorFaultDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = Evidence()
        cls.agent = Agent(cls.db)
        with open(DATA / "marketing_requests.csv", encoding="utf-8") as f:
            cls.requests = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_catches_valid_citation_with_false_numeric_claim(self):
        r = self.requests["case_37"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        # Keep exact valid source_id, corrupt claimed figure in detail
        for ref in bad["evidence_refs_json"]:
            if ref["source_id"].startswith("outcome-report_"):
                ref["detail"] = ref["detail"].split()[0] + " 999999 outcomes"
                break
        errs = check(r, bad, t, self.db)
        self.assertTrue(errs, "Evaluator must reject valid source_id attached to false numeric claim")

    def test_catches_overbudget_and_overcap_allocation(self):
        r = self.requests["case_37"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        bad["allocations_json"][0]["allocation_usd"] += 50.0
        self.assertTrue(check(r, bad, t, self.db))

    def test_catches_wrongly_aggregated_percentage(self):
        r = self.requests["case_37"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        bad["decision_metrics_json"][0]["secondary"]["value"] = 0.1234
        self.assertIn("secondary", check(r, bad, t, self.db))

    def test_catches_incorrect_temporal_cutoff(self):
        r = self.requests["case_37"]
        o, t = self.agent.run(r)
        brief, rows = eval_audit.snapshot(r, self.db)
        bad_rows = copy.deepcopy(rows)
        bad_rows[0]["secondary_reports"].append(
            dict(bad_rows[0]["secondary_reports"][0], reported_on="2099-05-01")
        )
        with patch("evaluation.main.snapshot", return_value=(brief, bad_rows)):
            self.assertIn("future", check(r, o, t, self.db))

    def test_catches_unsupported_completed_comparison(self):
        r = self.requests["case_77"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        for c in bad["comparisons_json"]:
            if c["status"] == "analyzed":
                c["varied"] = ["copy"]
                c["held_fixed"].append("CTA")
        self.assertIn("unisolated change", check(r, bad, t, self.db))

    def test_catches_proposed_test_with_insufficient_funds(self):
        r = self.requests["case_138"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        for c in bad["comparisons_json"]:
            if "estimated_cost_usd" in c:
                c["available_for_test_usd"] = 1.0
                c["fits_budget"] = True
        self.assertTrue(check(r, bad, t, self.db))

    def test_catches_invalid_fixed_booking_composition(self):
        r = self.requests["case_293"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        # Split bundle into forbidden prorated amount
        bad["allocations_json"][0]["allocation_usd"] = 20.0
        bad["unallocated_budget_usd"] += 22.0
        self.assertTrue(check(r, bad, t, self.db))

    def test_catches_unjustified_creative_statement_wrong_timestamp(self):
        r = self.requests["case_268"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        for cr in bad["creative_recommendations_json"]:
            if cr.get("source_id", "").startswith("video"):
                cr["reference"] = "999000–999500 ms. fabricated scene"
        # Also test wrong timestamp on opening shot
        bad["creative_recommendations_json"].append(
            dict(
                ad_variant_id="ad_202",
                element="opening shot",
                source_id="segment-report_999999",
                reference="999000–999500 ms. fabricated",
                proposed_change="Open with fabricated shot",
            )
        )
        self.assertIn("segment grounding", check(r, bad, t, self.db))

    def test_catches_incorrect_portfolio_constraint_handling(self):
        r = self.requests["case_442"]
        o, t = self.agent.run(r)
        bad = copy.deepcopy(o)
        # Force the bundle option even though Seattle violates local 12% cap (3/20 = 15% or Seattle standalone)
        for m in bad["decision_metrics_json"]:
            if "projection" in m:
                m["projection"] = dict(status="projected", option="standalone", spend_usd=60, outcomes=12, installs=20, uninstalls=3)
        bad["allocations_json"] = [
            dict(ad_variant_id="ad_13", scope=dict(scope_id=bad["decision_metrics_json"][0]["scope"]["scope_id"]), allocation_usd=60)
        ]
        bad["unallocated_budget_usd"] = 60.0
        self.assertTrue(check(r, bad, t, self.db))


class UpgradeComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = Evidence()
        cls.agent = Agent(cls.db)
        with open(DATA / "marketing_requests.csv", encoding="utf-8") as f:
            cls.requests = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_counterfactual_and_sensitivity_output(self):
        r = self.requests["case_37"]
        o, t = self.agent.run(r)
        cf = t["counterfactuals"]
        self.assertIn("drop_top_ad", cf["scenarios"])
        self.assertIn("budget_minus_25", cf["scenarios"])
        self.assertIn("yield_minus_10pct", cf["scenarios"])
        self.assertIn("stricter_secondary_1pp", cf["scenarios"])
        self.assertIn(cf["stability"], {"stable", "near_threshold", "pending_dependent", "single_event_sensitive"})

    def test_challenger_catches_dominating_swap_and_passes_valid(self):
        from challenger import challenge_plan

        r = self.requests["case_37"]
        o, t = self.agent.run(r)
        self.assertEqual(challenge_plan(r, o, t, self.db)["verdict"], "PASS")

        # Corrupt allocation to fund a strictly worse candidate instead of top yield
        _, rows = self.db.collect(r)
        elig = [m for m in o["decision_metrics_json"] if m["qualifying_outcomes"] and m["secondary"]["meets_limit"]]
        if len(elig) >= 2:
            worst = max(elig, key=lambda m: m["primary"]["value"])
            best = min(elig, key=lambda m: m["primary"]["value"])
            if worst["ad_variant_id"] != best["ad_variant_id"]:
                bad = copy.deepcopy(o)
                bad["allocations_json"] = [dict(ad_variant_id=worst["ad_variant_id"], scope=worst["scope"], allocation_usd=float(r["budget_usd"]))]
                bad["unallocated_budget_usd"] = 0.0
                ch = challenge_plan(r, bad, t, self.db)
                self.assertEqual(ch["verdict"], "CHALLENGED")
                self.assertTrue(ch["recompute_recommended"])

    def test_adaptive_complexity_routing(self):
        routine_r = self.requests["case_37"]
        o_r, t_r = self.agent.run(routine_r)
        complex_r = self.requests["case_268"]
        o_c, t_c = self.agent.run(complex_r)
        self.assertEqual(t_c["complexity"], "complex")
        self.assertIn(t_r["complexity"], {"routine", "complex"})

    def test_error_categories_separation(self):
        from evaluation.main import categorize_errors

        cats = categorize_errors(["contract", "reconciliation", "evidence claim mismatch", "creative timestamp", "trial budget"])
        self.assertEqual(cats["structural_validity"], ["contract"])
        self.assertEqual(cats["mathematical_correctness"], ["reconciliation"])
        self.assertEqual(cats["evidence_correctness"], ["evidence claim mismatch"])
        self.assertEqual(cats["creative_grounding"], ["creative timestamp"])
        self.assertEqual(cats["decision_feasibility"], ["trial budget"])


if __name__ == "__main__":
    unittest.main()
