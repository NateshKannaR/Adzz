"""Independent read path. No calls to Evidence.collect, metrics or the allocator."""

from collections import defaultdict
import re
from decimal import Decimal


def snapshot(r, db):
    cut = r["as_of"]
    extra = re.findall(r"\bdelivery_\d+\b", r["question"])
    placeholders = ",".join("?" for _ in extra) or "NULL"
    rows = db.query(
        f"""SELECT d.*,s.*,a.* FROM delivery_report d
      JOIN ads a ON a.ad_id=d.ad_id JOIN case_scopes s ON s.scope_id=d.scope_id
      WHERE a.campaign_id=? AND d.delivery_date<=?
      AND (s.case_id=? OR (s.case_id IS NULL AND d.delivery_id IN ({placeholders})))
      ORDER BY d.rowid""",
        r["campaign_id"],
        cut,
        r["case_id"],
        *extra,
    )
    index = {x["delivery_id"]: x for x in rows}
    ids = ",".join("?" for _ in index) or "NULL"
    for table in [
        "ab_tests",
        "video_segment_metrics",
        "secondary_reports",
        "outcome_reports",
    ]:
        for x in rows:
            x[table] = []
        for record in db.query(
            f"SELECT * FROM {table} WHERE reported_on<=? AND delivery_id IN ({ids}) ORDER BY reported_on DESC",
            cut,
            *index,
        ):
            index[record["delivery_id"]][table].append(record)
    for x in rows:
        d = x["delivery_id"]
        for label, sql, args in [
            (
                "outcome",
                """SELECT * FROM outcome_reports WHERE delivery_id=? AND event=? AND stage='outcome'
          AND lower(coalesce(measurement_definition,'')) NOT LIKE '%operational%' AND reported_on<=? ORDER BY reported_on DESC""",
                (d, r["success_event"], cut),
            ),
            (
                "secondary",
                "SELECT * FROM secondary_reports WHERE delivery_id=? AND reported_on<=? AND metric=? ORDER BY reported_on DESC",
                (d, cut, r["secondary_metric"]),
            ),
            (
                "limit",
                "SELECT * FROM ad_limits WHERE ad_id=? AND scope_id=? AND max(reported_on,effective_on)<=? ORDER BY effective_on DESC,reported_on DESC",
                (x["ad_id"], x["scope_id"], cut),
            ),
        ]:
            x[label] = next(iter(db.query(sql + " LIMIT 1", *args)), {})
    return db.briefs[r["campaign_id"]], rows


def policies(r, o, rows, require):
    q = r["question"]
    allocations = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): Decimal(str(a["allocation_usd"]))
        for a in o["allocations_json"]
    }
    ceilings = {}
    members = ()
    q_norm = re.sub(r"\$(\d+),(\d+)", r"$\1\2", q.lower())
    for line in re.split(r"(?<=[.;])\s+", q_norm):
        if not any(w in line for w in ("shared", "combined", "joint", "aggregate")):
            continue
        ids = re.findall(r"\bad_\d+\b", line)
        if ids:
            members = tuple(sorted(ids))
        dates = re.findall(r"\d{4}-\d\d-\d\d", line)
        amounts = re.findall(r"\$([0-9.]+\d|\d)", line)
        if members and amounts and dates and max(dates) <= r["as_of"]:
            ceilings[members] = max(
                ceilings.get(members, ("", 0)), (max(dates), Decimal(amounts[0]))
            )
    for ids, (_, cap) in ceilings.items():
        require(
            sum(v for (a, s), v in allocations.items() if a in ids) <= cap,
            "combined cap",
        )
    if "fixed booking options" in q:
        by_ad = {
            x["ad_variant_id"]: x
            for x in o["decision_metrics_json"]
            if "option" in x.get("projection", {})
        }
        for (a, s), v in allocations.items():
            if a not in by_ad:
                require(False, "signed terms")
                continue
            p = by_ad[a]["projection"]
            region = next((x["region"] for x in rows if x["scope_id"] == s), "")
            if p["option"] == "bundle":
                terms = f"${v} on {region} {a} for {p['outcomes']}"
                counts = f"{p['installs']} {region} installs"
                require(
                    terms in q
                    and counts in q
                    and len(allocations) == len(re.findall(r"\$\d+ on [A-Za-z][A-Za-z\s-]+? ad_", q)),
                    "signed bundle",
                )
                require(
                    bool(
                        re.search(rf"{p['uninstalls']}(?: uninstall)? from {counts}", q)
                    ),
                    "signed counts",
                )
            else:
                require(
                    f"${v} on {a} in {region} for {p['outcomes']} qualifying orders from {p['installs']} installs with {p['uninstalls']} expected"
                    in q,
                    "signed terms",
                )
    notes = " ".join(x["limit"].get("reason", "") for x in rows)
    ask = re.search(
        r"\$(\d+)(?: of media)?(?:-| )(?:per|for each)[- ]arm", q + " " + notes
    )
    if ask:
        fee = re.search(r"(?:one-time |setup is )\$(\d+)", q + " " + notes)
        total = 2 * int(ask[1]) + (int(fee[1]) if fee else 0)
        require(
            any(c.get("estimated_cost_usd") == total for c in o["comparisons_json"]),
            "quoted cost",
        )
    for c in o["comparisons_json"]:
        if c["status"] == "analyzed":
            participants = [
                x
                for x in rows
                if any(z["comparison_id"] == c["comparison_id"] for z in x["ab_tests"])
            ]
            require(
                all(x["delivery_id"] in c["finding"] for x in participants),
                "missing delivery",
            )
            for field, name in [
                ("ad_copy", "copy"),
                ("cta", "CTA"),
                ("media_path", "asset"),
            ]:
                if len(set(x[field] for x in participants)) > 1:
                    require(
                        name in c["varied"] and name not in c["held_fixed"],
                        "unisolated change",
                    )
        else:
            require(
                len(set(c["arms"])) == 2
                and bool(c["held_fixed"])
                and r["objective"] in c["decision_rule"],
                "test design",
            )
    for a in o["creative_recommendations_json"]:
        if a.get("element") == "opening shot":
            segments = [
                v
                for x in rows
                if x["ad_id"] == a["ad_variant_id"]
                for v in x["video_segment_metrics"]
                if v["segment_report_id"] == a.get("source_id")
            ]
            require(
                any(
                    f"{v['segment_start_ms']}–{v['segment_end_ms']} ms"
                    in a["reference"]
                    for v in segments
                ),
                "segment grounding",
            )
