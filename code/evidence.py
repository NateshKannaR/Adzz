import sqlite3, re, math
from collections import defaultdict
from models import ROOT

DATA = ROOT / "dataset"


class Evidence:
    def __init__(self):
        self.db = sqlite3.connect(":memory:", uri=True)
        self.db.row_factory = sqlite3.Row
        self.briefs = {}
        self.peer_ads_cache = {}
        for p in DATA.glob("campaign_briefs/*.md"):
            s = p.read_text()
            self.briefs[re.search(r"campaign_\d+", s)[0]] = s
        for f in DATA.glob("*.sqlite"):
            self.db.execute("attach ? as " + f.stem, (f.as_uri() + "?mode=ro",))
        self.db.execute("pragma query_only=1")

    def query(self, sql, *args):
        return list(map(dict, self.db.execute(sql, args)))

    def peer_ads(self, campaign_id):
        if campaign_id not in self.peer_ads_cache:
            self.peer_ads_cache[campaign_id] = self.query(
                "select * from ads where campaign_id=? and ad_source='peer'",
                campaign_id,
            )
        return self.peer_ads_cache[campaign_id]

    def collect(self, r):
        date = r["as_of"]
        brief = self.briefs[r["campaign_id"]]
        rows = self.query(
            """select * from case_scopes join delivery_report using(scope_id) join ads using(ad_id)
   where case_id=? and campaign_id=? and delivery_date<=?""",
            r["case_id"],
            r["campaign_id"],
            date,
        )
        for d in re.findall(r"delivery_\d+", r["question"]):
            if not any(x["delivery_id"] == d for x in rows):
                rows += self.query(
                    "select * from case_scopes join delivery_report using(scope_id) join ads using(ad_id) where case_id is null and campaign_id=? and delivery_id=? and delivery_date<=?",
                    r["campaign_id"],
                    d,
                    date,
                )
        for x in rows:
            for t in [
                "outcome_reports",
                "secondary_reports",
                "ab_tests",
                "video_segment_metrics",
            ]:
                x[t] = self.query(
                    f"select * from {t} where delivery_id=? and reported_on<=? order by reported_on desc",
                    x["delivery_id"],
                    date,
                )
            x["limit"] = next(
                iter(
                    self.query(
                        "select * from ad_limits where scope_id=? and ad_id=? and reported_on<=? and effective_on<=? order by effective_on desc,reported_on desc",
                        x["scope_id"],
                        x["ad_id"],
                        date,
                        date,
                    )
                ),
                {},
            )
            x["outcome"] = next(
                (
                    v
                    for v in x["outcome_reports"]
                    if v["stage"] == "outcome"
                    and v["event"] == r["success_event"]
                    and "operational" not in (v["measurement_definition"] or "").lower()
                ),
                {},
            )
            x["secondary"] = next(
                (
                    v
                    for v in x["secondary_reports"]
                    if v["metric"] == r["secondary_metric"]
                ),
                {},
            )
        return brief, rows


def groups(rows, key):
    out = defaultdict(list)
    for x in rows:
        out[key(x)].append(x)
    return out


def total(xs, k):
    v = [x.get(k) for x in xs]
    return None if None in v else sum(v)


def rnd(v):
    return None if v is None else round(v, 6)


def status(xs, v):
    if any(x.get("settles_on") for x in xs):
        return "pending"
    return "unavailable" if v is None else "confirmed"


def metrics(r, xs):
    x = xs[0]
    a = x["ad_id"]
    q = r["question"]
    o = r["objective"]
    l = x["limit"]
    cost = round(total(xs, "spend_usd"), 2)
    outs = [d["outcome"] for d in xs]
    secs = [d["secondary"] for d in xs]
    n = total(outs, "count")
    u = total(secs, "numerator")
    v = total(secs, "denominator")
    rate = (
        u * 100 / v
        if v and u is not None and len({z.get("window_days") for z in secs}) == 1
        else None
    )
    op = r["secondary_operator"]
    bound = float(r["secondary_limit_pct"])
    ok = None if rate is None else (rate <= bound if op == "<=" else rate >= bound)
    q_norm = re.sub(r"\$(\d+),(\d+)", r"$\1\2", q)
    term = re.search(r"Contribution is \$([\d.]+)", l.get("reason", ""))
    prices = re.findall(
        r"\$(\d+(?:\.\d+)?)(?:\s*/\s*unit|\s+per (?:qualifying )?unit)?\s+for\s+(ad_\d+)",
        q_norm,
    )
    unit = float(
        term[1]
        if term
        else dict((b, p) for p, b in prices).get(a, r["outcome_value_usd"] or 0)
    ) - float(r["incentive_cost_usd"] or 0)
    value = (
        (cost / n if n else None)
        if o == "cost_per_outcome"
        else n
        if o == "max_confirmed_outcomes"
        else n * unit - cost
        if unit > 0 and n != None
        else None
    )
    m = dict(
        ad_variant_id=a,
        scope=dict(scope_id=x["scope_id"]),
        delivery_ids=[d["delivery_id"] for d in xs],
        spend_usd=cost,
        qualifying_outcomes=n,
        primary=dict(
            name=o,
            unit="count" if o == "max_confirmed_outcomes" else "USD",
            value=rnd(value),
            status=status(outs, value),
        ),
        secondary=dict(
            name=r["secondary_metric"],
            unit="percent",
            value=rnd(rate),
            numerator=u,
            denominator=v,
            status=status(secs, rate),
            operator=op,
            limit=bound,
            meets_limit=ok,
        ),
    )
    if o == "net_value":
        m["unit_contribution_usd"] = rnd(unit)
    if (
        "worst-case" in q
        and u is None
        and v
        and (audit := re.search(r"(\d+) misroutes? (?:among|out of|in) (?:the )?(\d+)", q))
    ):
        low = int(audit[1])
        high = low + v - int(audit[2])
        m["bounds"] = dict(
            best_pct=100 * low / v,
            worst_pct=100 * high / v,
            tolerable_additional=math.floor(bound * v / 100) - low,
        )
        m["secondary"]["meets_limit"] = high * 100 <= bound * v
    if "zero live-mode misroutes" in q.lower() and r["secondary_metric"] != "live_mode_misrouting_rate":
        extra_secs = [
            next(
                (z for z in d.get("secondary_reports", []) if z["metric"] == "live_mode_misrouting_rate"),
                {},
            )
            for d in xs
        ]
        eu = total(extra_secs, "numerator")
        ev = total(extra_secs, "denominator")
        extra_ok = (
            bool(extra_secs)
            and all(not z.get("settles_on") for z in extra_secs)
            and eu == 0
            and bool(ev)
        )
        m["extra_secondary_check"] = dict(
            metric="live_mode_misrouting_rate",
            numerator=eu,
            denominator=ev,
            meets_limit=extra_ok,
            report_ids=[z["report_id"] for z in extra_secs if z.get("report_id")],
        )
    if cost and n is not None:
        price = l.get("max_spend_usd") or float(r["budget_usd"])
        count = math.floor(price * n / cost + 1e-9)
        m["projection"] = dict(
            status="projected",
            spend_usd=price,
            outcomes=count,
            net_usd=round(count * unit - price, 2) if unit else None,
        )
    return m
