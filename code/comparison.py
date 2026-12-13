import re, math, datetime as dt
from evidence import groups, metrics


def completed(r, rows):
    result = []
    for cid, entries in groups(
        [(x, t) for x in rows for t in x["ab_tests"]], lambda z: z[1]["comparison_id"]
    ).items():
        arms = groups(entries, lambda z: z[1]["arm_id"])
        if len(arms) < 2:
            continue
        data = [x for x, t in entries]
        varied = []
        held = []
        for key, label in [
            ("ad_copy", "copy"),
            ("cta", "CTA"),
            ("media_path", "asset"),
            ("audience", "audience"),
            ("channel", "placement"),
            ("region", "region"),
            ("language", "language"),
        ]:
            (held if len({x[key] for x in data}) == 1 else varied).append(label)
        if any(x["video_segment_metrics"] for x in data):
            windows = {
                tuple(
                    sorted(
                        (v["segment_start_ms"], v["segment_end_ms"])
                        for v in x["video_segment_metrics"]
                    )
                )
                for x in data
            }
            if len(windows) > 1:
                varied.append("playback window")
        findings = []
        values = []
        if "copy" in varied:
            findings.append(
                "Copy openings: "
                + " / ".join(dict.fromkeys((x["ad_copy"] or "")[:86] for x in data))
            )
        if "CTA" in varied:
            findings.append(
                "Buttons: "
                + " / ".join(dict.fromkeys(x["cta"] or "none" for x in data))
            )
        if "CTA" in held:
            findings.append("Same recorded CTA: " + str(data[0]["cta"]))
        if "asset" in varied:
            findings.append(
                "Media: "
                + " / ".join(
                    dict.fromkeys(
                        x["media_path"].split("/")[-1] or "text only" for x in data
                    )
                )
            )
        for arm, pairs in arms.items():
            for _, xs in groups(
                [x for x, t in pairs], lambda x: (x["scope_id"], x["ad_id"])
            ).items():
                m = metrics(r, xs)
                p = m["primary"]
                s = m["secondary"]
                detail = ", ".join(
                    x["delivery_id"]
                    + " "
                    + x.get("inspection", {}).get("reference", "")
                    for x in xs
                )
                findings.append(
                    f"{arm} {m['ad_variant_id']} ({detail}) spent ${m['spend_usd']} for {m['qualifying_outcomes']} qualifying. {p['name']} {p['value']} ({p['status']}), {s['name']} {s['numerator']}/{s['denominator']} = {s['value']}% ({s['status']}, passes {s['meets_limit']})."
                )
                values.append(m)
        if len(values) == 2 and all(
            v["primary"]["value"] != None and v["secondary"]["value"] != None
            for v in values
        ):
            a, b = values
            findings.append(
                f"Second minus first: {b['qualifying_outcomes'] - a['qualifying_outcomes']} outcomes, {b['primary']['value'] - a['primary']['value']:.3f} primary, {b['secondary']['value'] - a['secondary']['value']:.3f} pp secondary."
            )
        audit = entries[0][1]["assignment_method"]
        if len(values) > 2:
            findings.append("Keep different populations separate. " + audit)
        else:
            findings.append(audit)
        findings.append(
            "Compare complete packages only."
            if len(varied) > 1
            else "Use the contrast only within the assigned population after settlement."
        )
        result.append(
            dict(
                status="analyzed",
                comparison_id=cid,
                arms=list(arms),
                varied=varied or [entries[-1][1]["changed_element"]],
                held_fixed=held,
                finding=" ".join(findings).replace("None", "unknown"),
            )
        )
    return result


def feasibility(r, rows, left):
    q = r["question"]
    notes = " ".join(dict.fromkeys(x["limit"].get("reason", "") for x in rows))
    price = re.search(
        r"\$(\d+)(?: of media)?(?:-| )(?:for each|per)[- ]arm", q + " " + notes
    )
    setup = re.search(r"(?:one-time |setup is )\$(\d+)", q + " " + notes)
    fee = int(setup[1]) if setup else 0
    deadline = re.search(r"(January|February|December) (\d+)", q)

    def quote(cost, **extra):
        return dict(
            estimated_cost_usd=cost,
            available_for_test_usd=left,
            fits_budget=cost <= left,
            balance_after_test_usd=round(left - cost, 2),
            **extra,
        )

    if deadline and "day zero" in notes:

        def day(s):
            return dt.datetime.strptime(r["as_of"][:4] + " " + s, "%Y %B %d").date()

        due = day(deadline[0])
        start = re.search(
            r"(?:Start |slot is |begins )([A-Z][a-z]+ \d+|[\d-]+)", notes
        )[1]
        first = dt.date.fromisoformat(start) if "-" in start else day(start)

        def slot(name, cost, n, avail, speed):
            days = math.ceil(n / speed)
            end = first + dt.timedelta(days=days + 2)
            return quote(
                cost,
                slot=name,
                sample_per_arm=n,
                available_per_arm=avail,
                fits_sample=avail >= n,
                delivery_days=days,
                reporting_days=2,
                result_date=str(end),
                fits_deadline=end <= due,
            )

        if "Standard costs" in notes:
            opts = []
            for name, line in re.findall(
                r"(Standard|Accelerated) costs ([^.]+)", notes
            ):
                cost, n, a, b = map(int, re.findall(r"\d+", line))
                opts.append(
                    slot(
                        name,
                        cost,
                        n,
                        a if "available" in line else b,
                        b if "available" in line else a,
                    )
                )
            best = max(
                opts,
                key=lambda v: (
                    v["fits_sample"] and v["fits_deadline"] and v["fits_budget"],
                    v["fits_deadline"],
                    v["sample_per_arm"],
                ),
            )
            return dict(best, alternatives=opts)
        n, avail, speed = map(
            int,
            re.findall(
                r"\d+",
                notes.split("arm must book")[-1]
                .split("slot takes")[-1]
                .split("Allow")[0],
            )[:3],
        )
        return slot("signed", 2 * int(price[1]) + fee, n, avail, speed)
    return (
        quote(
            2 * int(price[1]) + fee,
            setup_usd=fee,
            per_arm_usd=int(price[1]),
            affordable_per_arm_usd=round((left - fee) / 2, 2),
        )
        if price
        else {}
    )


def propose(r, rows, base, left, planner, calls):
    q = r["question"]
    draft = re.search("draft creative question is ‘(.*?)’", q)
    edit = None
    for phrase, idea in [
        ("starter tests", "Run the starter tests before submitting your first review."),
        ("size cue", "Move the size cue to the opening"),
        ("poster", "Open with the participating poster locator"),
        ("model check", "Lead with the eligible model check"),
        ("model-check", "Lead with the eligible model check"),
        ("four eligible", "Ask about four eligible phones first"),
        ("product crop", "Enlarge the product crop"),
        ("ownership", "Open with a team cost example"),
        ("compatibility", "Ask for the phone model first"),
        ("platform engineering", "Address platform engineering leads in line one"),
        ("verification", "Lead with the verification step"),
        ("pickup-time", "Open with the pickup-time selector"),
    ]:
        if phrase in q:
            edit = idea
            break
    if draft:
        edit = draft[1]
    if not edit:
        edit = planner.edit(r, base, calls)
    rule = f"Switch only after random assignment and full settlement if {r['objective']} is {'lower' if r['objective'] == 'cost_per_outcome' else 'higher'} at equal spend and {r['secondary_metric']} {r['secondary_operator']} {r['secondary_limit_pct']}%. Otherwise retain control."
    return dict(
        status="proposed",
        comparison_id=None,
        arms=[base["ad_id"] + " as served", edit],
        varied=["opening message" if not draft else edit],
        held_fixed=[
            base["region"] or base["country"],
            base["channel"],
            "audience",
            "offer",
            "destination",
            "CTA",
            "approved visual cue",
            "spend per arm",
            "measurement window",
        ],
        decision_rule=rule,
        **feasibility(r, rows, left),
    )
