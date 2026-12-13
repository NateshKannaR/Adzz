import csv, unittest, copy
from evidence import DATA, Evidence, metrics
from allocator import optimize
from evaluation.main import check
from agent import Agent
from comparison import completed, feasibility


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = Evidence()
        with open(DATA / "marketing_requests.csv") as f:
            cls.requests = list(csv.DictReader(f))
        cls.r = next(
            r
            for r in cls.requests
            if r["objective"] == "cost_per_outcome"
            and "available room" in r["question"]
        )
        cls.o, cls.t = Agent(cls.db).run(cls.r)
        cls.x = cls.db.collect(cls.r)[1][0]

    def test_cutoff(self):
        for r in self.requests:
            for x in self.db.collect(r)[1]:
                self.assertLessEqual(x["delivery_date"], r["as_of"])
                for name in [
                    "outcome_reports",
                    "secondary_reports",
                    "video_segment_metrics",
                    "ab_tests",
                ]:
                    self.assertTrue(
                        all(v["reported_on"] <= r["as_of"] for v in x[name])
                    )
                self.assertLessEqual(x["limit"].get("effective_on", ""), r["as_of"])
                if x["secondary"]:
                    self.assertEqual(
                        x["secondary"]["reported_on"],
                        max(
                            v["reported_on"]
                            for v in x["secondary_reports"]
                            if v["metric"] == r["secondary_metric"]
                        ),
                    )

    def test_status(self):
        for count, date, want in [
            (0, None, "unavailable"),
            (None, "2099-01-01", "pending"),
        ]:
            x = dict(self.x, outcome=dict(count=count, settles_on=date))
            m = metrics(self.r, [x])
            self.assertEqual(m["primary"]["status"], want)
            self.assertEqual(m["qualifying_outcomes"], count)
            self.assertFalse(optimize(self.r, [(x, m)])[0])

    def test_weight(self):
        def row(n, d):
            return dict(
                self.x, secondary=dict(numerator=n, denominator=d, window_days=7)
            )

        self.assertEqual(
            metrics(self.r, [row(1, 2), row(0, 98)])["secondary"]["value"], 1
        )
        self.assertIsNone(metrics(self.r, [row(0, 0)])["secondary"]["value"])

    def test_scopes(self):
        for patch in [
            dict(eligible=0),
            dict(ad_source="peer"),
            dict(max_spend_usd=0),
            dict(limit=dict(remaining_capacity=0)),
            dict(cleared=False),
        ]:
            x = dict(self.x, **patch)
            self.assertFalse(optimize(self.r, [(x, metrics(self.r, [x]))])[0])

    def test_corruptions(self):
        self.assertFalse(check(self.r, self.o, self.t, self.db))
        bad_future = copy.deepcopy(self.t)
        for mutate in [
            lambda o: o.update(case_id="foreign"),
            lambda o: o["allocations_json"][0].update(ad_variant_id="foreign"),
            lambda o: o["evidence_refs_json"].append(dict(source_id="foreign")),
            lambda o: o.update(
                unallocated_budget_usd=o["unallocated_budget_usd"] + 0.01
            ),
            lambda o: o["decision_metrics_json"][0]["primary"].update(value=-1),
            lambda o: o["decision_metrics_json"][0]["secondary"].update(value=99.9),
            lambda o: o["allocations_json"].append(copy.deepcopy(o["allocations_json"][0])),
            lambda o: o["allocations_json"][0].update(allocation_usd=999999.0),
            lambda o: o["creative_recommendations_json"].append(
                dict(ad_variant_id="foreign", element="copy", reference="", proposed_change="x")
            ),
        ]:
            o = copy.deepcopy(self.o)
            mutate(o)
            self.assertTrue(check(self.r, o, self.t, self.db))

        # Test future report, invalid comparison arms, and invalid test cost mutations.
        from unittest.mock import patch
        from evaluation import audit as eval_audit

        brief, rows = eval_audit.snapshot(self.r, self.db)
        future_rows = copy.deepcopy(rows)
        future_rows[0]["outcome_reports"].append(
            dict(future_rows[0]["outcome_reports"][0], reported_on="2099-01-01")
        )
        with patch("evaluation.main.snapshot", return_value=(brief, future_rows)):
            self.assertIn("future", check(self.r, self.o, self.t, self.db))

        comp_req = next(
            r
            for r in self.requests
            if any(c["status"] == "analyzed" for c in Agent(self.db).run(r)[0]["comparisons_json"])
        )
        comp_o, comp_t = Agent(self.db).run(comp_req)
        bad_comp = copy.deepcopy(comp_o)
        for c in bad_comp["comparisons_json"]:
            if c["status"] == "analyzed":
                c["arms"] = ["wrong_arm"]
        self.assertIn("arm evidence", check(comp_req, bad_comp, comp_t, self.db))

        cost_req = next(
            r
            for r in self.requests
            if any("estimated_cost_usd" in c for c in Agent(self.db).run(r)[0]["comparisons_json"])
        )
        cost_o, cost_t = Agent(self.db).run(cost_req)
        bad_cost = copy.deepcopy(cost_o)
        for c in bad_cost["comparisons_json"]:
            if "estimated_cost_usd" in c:
                c["estimated_cost_usd"] += 1
        self.assertTrue(check(cost_req, bad_cost, cost_t, self.db))

    def test_multi_scope_placement_approval(self):
        agent = Agent(self.db)
        for cid, want_ad in [("case_452", "ad_72"), ("case_595", "ad_71")]:
            req = next(r for r in self.requests if r["case_id"] == cid)
            o, t = agent.run(req)
            self.assertFalse(check(req, o, t, self.db))
            self.assertEqual([a["ad_variant_id"] for a in o["allocations_json"]], [want_ad])

    def test_dual_secondary_safety_check(self):
        req = next(r for r in self.requests if r["case_id"] == "case_382")
        o, t = Agent(self.db).run(req)
        self.assertFalse(check(req, o, t, self.db))
        self.assertEqual(len(o["allocations_json"]), 1)
        brief, rows = self.db.collect(req)
        bad_rows = copy.deepcopy(rows)
        for x in bad_rows:
            for sr in x["secondary_reports"]:
                if sr["metric"] == "live_mode_misrouting_rate":
                    sr["numerator"] = 1
        items = [(x, metrics(req, [x])) for x in bad_rows]
        alloc, _ = optimize(req, items)
        self.assertEqual(alloc, [])

    def test_peer_brief_and_paraphrase(self):
        from planning import terms

        req = next(r for r in self.requests if r["case_id"] == "case_275")
        o, t = Agent(self.db).run(req)
        self.assertFalse(check(req, o, t, self.db))
        self.assertTrue(o["creative_recommendations_json"])
        self.assertIsNone(o["creative_recommendations_json"][0]["ad_variant_id"])
        self.assertTrue(any(ref["source_id"] in {"ad_77", "ad_78"} for ref in o["evidence_refs_json"]))

        para = dict(
            self.r,
            question="Need minimum of 15 confirmed outcomes. Spend $25 for each arm with setup $10.",
        )
        parsed = terms(para)
        self.assertEqual(parsed.minimum, 15)
        self.assertEqual(parsed.arm_price, 25.0)
        self.assertEqual(parsed.fee, 10.0)

    def test_worst_case_non_100_denominator(self):
        req = next(r for r in self.requests if r["case_id"] == "case_642")
        x = copy.deepcopy(self.db.collect(req)[1][1])
        x["secondary"] = dict(
            x["secondary"],
            numerator=None,
            denominator=200,
            settles_on="2099-01-01",
        )
        m = metrics(req, [x])
        self.assertEqual(m["bounds"]["best_pct"], 0.0)
        self.assertEqual(m["bounds"]["worst_pct"], 51.0)
        self.assertFalse(m["secondary"]["meets_limit"])

    def test_fixed(self):
        for r in self.requests:
            if "fixed booking options" in r["question"]:
                rows = self.db.collect(r)[1]
                items = [(x, metrics(r, [x])) for x in rows]
                a, left = optimize(r, items)
                self.assertEqual(
                    sum(x["allocation_usd"] for x in a) + left, float(r["budget_usd"])
                )
                p = [m["projection"] for x, m in items if "option" in m["projection"]]
                self.assertEqual(len(p), 2)
                self.assertLessEqual(
                    sum(x["uninstalls"] for x in p) * 100,
                    sum(x["installs"] for x in p) * float(r["secondary_limit_pct"]),
                )

    def test_test_cost(self):
        r = dict(self.r, question="Spend $23 per arm with a one-time $7 fee")
        self.assertFalse(feasibility(r, [], 52)["fits_budget"])
        self.assertTrue(feasibility(r, [], 53)["fits_budget"])

    def test_multivariate(self):
        for r in self.requests:
            if "single creative edit" in r["question"]:
                for c in completed(r, self.db.collect(r)[1]):
                    if len(c["varied"]) > 1:
                        self.assertIn("complete packages", c["finding"])

    def test_independent_snapshot_and_repair(self):
        from main import repair
        from unittest.mock import patch

        agent = Agent(self.db)
        brief, bad = self.db.collect(self.r)
        bad[0]["outcome"]["count"] = 999999
        with patch.object(Evidence, "collect", return_value=(brief, bad)):
            o, t = agent.run(self.r)
            errors = check(self.r, o, t, self.db)
            self.assertIn("reconciliation", errors)
            fixed, trace, action = repair(agent, self.db, self.r, o, t, errors)
            self.assertTrue(action.startswith("recover"))
            self.assertFalse(check(self.r, fixed, trace, self.db))

    def test_missing_delivery(self):
        o = copy.deepcopy(self.o)
        o["decision_metrics_json"].pop()
        self.assertIn("metric coverage", check(self.r, o, self.t, self.db))

    def test_overlapping_caps(self):
        from planning import terms

        r = dict(
            self.r,
            question="Shared cap covers ad_1 and ad_2 together. Shared cap published and effective on 2020-01-01 is $22. Shared cap published and effective on 2099-01-01 is $100. Shared cap covers ad_2 and ad_3 together. Shared cap published and effective on 2020-01-01 is $16.",
        )
        self.assertEqual(len(terms(r).caps), 2)
        items = []
        for i in [1, 2, 3]:
            x = dict(
                self.x, ad_id=f"ad_{i}", scope_id=str(i), limit={}, max_spend_usd=None
            )
            items.append((x, metrics(r, [x])))
        a, left = optimize(r, items)
        self.assertEqual(sum(z["allocation_usd"] for z in a), 38)

    def test_signed_policy(self):
        agent = Agent(self.db)
        for r in self.requests:
            if "fixed booking options" in r["question"]:
                o, t = agent.run(r)
                self.assertFalse(check(r, o, t, self.db))
                for m in o["decision_metrics_json"]:
                    if "option" in m["projection"]:
                        m["projection"]["outcomes"] += 1
                self.assertTrue(check(r, o, t, self.db))

    def test_objective_order(self):
        r = dict(self.r, objective="net_value", outcome_value_usd="20")
        items = []
        for i, cost in enumerate([100, 50]):
            x = dict(
                self.x,
                ad_id=str(i),
                spend_usd=cost,
                limit={},
                max_spend_usd=None,
                outcome=dict(count=10),
            )
            items.append((x, metrics(r, [x])))
        self.assertEqual(optimize(r, items)[0][0]["ad_variant_id"], "1")
        for x, m in items:
            m["unit_contribution_usd"] = 1
        self.assertEqual(optimize(r, items)[0], [])


if __name__ == "__main__":
    unittest.main()
