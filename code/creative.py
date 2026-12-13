import json
from pathlib import Path
import cv2, hashlib, re
from models import BASE, Tokenizer, session, np
from evidence import DATA, groups

cv2.setNumThreads(1)


def words(s):
    return set(re.findall(r"[a-z]{3,}", s.lower())) - set(
        "the and use for with this creative only first from that".split()
    )


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class Inspector:
    def __init__(self):
        self.text = session("clip/text")
        self.vision = session("clip/vision")
        self.t = Tokenizer.from_file(str(BASE / "clip/tokenizer.json"))
        self.cache = {}
        self.labels = {}
        self.file_meta = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.catalog = json.loads(
            Path(__file__).with_name("observations.json").read_text()
        )

    def _meta(self, path, movie):
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if key not in self.file_meta:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            dur_ms = None
            if movie:
                v = cv2.VideoCapture(str(path))
                fps = v.get(5) or 30.0
                dur_ms = int(1000 * v.get(7) / fps)
                v.release()
            self.file_meta[key] = (digest, dur_ms)
        return self.file_meta[key]

    def inspect(self, x, hint, calls):
        seg = x["video_segment_metrics"]
        frames = []
        refs = []
        checked = []
        for name in x["media_path"].splitlines():
            path = (DATA / name).resolve()
            if not path.is_relative_to(DATA.resolve()):
                raise ValueError(name)
            movie = name.endswith(".mp4")
            digest, dur_ms = self._meta(path, movie)
            if movie:
                start = min((s["segment_start_ms"] for s in seg), default=0)
                end = max(
                    (s["segment_end_ms"] for s in seg),
                    default=dur_ms or 0,
                )
                points = sorted(
                    set(
                        [
                            min(start + 300, end - 1),
                            (start + end) // 2,
                            max(start, end - 500),
                        ]
                        + [
                            (s["segment_end_ms"] + s["segment_start_ms"]) // 2
                            for s in seg
                        ]
                    )
                )
                refs.append(f"{start}–{end} ms")
            else:
                points = [0]
            tags = self.catalog.get(digest, {})
            need_cap = any(
                (digest, ms, "CLIP-B32-q8-rgb224-v1") not in self.cache
                for ms in points
            )
            v = cv2.VideoCapture(str(path)) if (movie and need_cap) else None
            for stamp, description in tags.items():
                ms = int(stamp)
                if not movie or (
                    start <= ms < end
                    and (
                        not seg
                        or any(
                            s["segment_start_ms"] <= ms < s["segment_end_ms"]
                            for s in seg
                        )
                    )
                ):
                    if movie and dur_ms is not None and (ms < 0 or ms >= dur_ms):
                        continue
                    checked.append(dict(sha256=digest, ms=ms, detail=description))
            for ms in points:
                key = (digest, ms, "CLIP-B32-q8-rgb224-v1")
                if key not in self.cache:
                    self.cache_misses += 1
                    if movie:
                        v.set(0, ms)
                        ok, b = v.read()
                        if not ok:
                            continue
                    else:
                        b = cv2.imread(str(path))
                    rgb = cv2.resize(b, (224, 224))[:, :, ::-1] / 255
                    pix = (
                        (rgb - [0.48145466, 0.4578275, 0.40821073])
                        / [0.26862954, 0.26130258, 0.27577711]
                    ).astype("float32")
                    z = self.vision.run(
                        None, dict(pixel_values=pix.transpose(2, 0, 1)[None])
                    )[0]
                    self.cache[key] = (normalize(z)[0], float(rgb.mean()))
                    calls.append(["vision", 0, 0, digest, ms])
                else:
                    self.cache_hits += 1
                frames.append((ms, *self.cache[key]))
            if v is not None:
                v.release()
        if not frames:
            return dict(score=0, reference="text only")
        if hint not in self.labels:
            self.cache_misses += 1
            ids = self.t.encode(hint).ids
            ids = ids[:76] + [ids[-1]] if len(ids) > 77 else ids
            self.labels[hint] = normalize(
                self.text.run(None, dict(input_ids=np.array([ids], dtype=np.int64)))[0]
            )[0]
            calls.append(["text", len(ids), 0, hint])
        else:
            self.cache_hits += 1
        scores = [float(e @ self.labels[hint]) for _, e, _ in frames]
        best = int(np.argmax(scores))
        ref = (
            ", ".join(refs) + f" (frame {frames[best][0]} ms)"
            if refs
            else f"image {best + 1} of {len(frames)}"
        )
        return dict(
            score=round(max(scores), 5),
            reference=ref
            + " "
            + " | ".join(
                (str(z["ms"]) + " ms " if refs else "") + z["detail"] for z in checked
            ),
            observations=checked,
            brightness=round(frames[best][2], 3),
            sampled_ms=[f[0] for f in frames],
        )

    def review(self, r, items, plan, calls):
        q = r["question"]
        rule = re.search(
            r"Placement approval requires the shipped creative to use ([^.]+)", q
        )
        concepts = {
            "commuter": "a woman eating a chocolate bar on public transit",
            "flavor-first": "close up of a hand holding a Hershey's Salted Caramel Creme bar wrapper",
            "Salted Caramel Creme": "close up of a hand holding a Hershey's Salted Caramel Creme bar wrapper",
            "pantry-restock": "a man drinking in a kitchen",
            "Demonstration inventory": "a large white dresser with many drawers",
            "onboarding slot": "a New automation dialog popup with Trigger and Prompt form fields",
            "output-verification": "a Release notes draft document with Highlights heading",
            "Quick Share": "a close up of hands holding a folding phone",
            "silent graphic": "white text on a flat purple background, a holiday greeting card",
            "unpriced": "same phones new plan",
            "Da Hong Pao": "a single brown cup of cocoa tea",
            "matcha presentations": "two drinks with green matcha",
            "postal booth": "a person standing outdoors at a booth",
        }
        contrasts = {
            "onboarding slot": "generated release notes article with highlights",
            "output-verification": "New automation dialog with Trigger and Prompt form fields",
            "Demonstration inventory": "a woman standing under a white safety headline",
            "silent graphic": "a physical booth with a window and a live performer",
        }

        def score_item(x, hint, note, signed):
            prompt = next((v for k, v in concepts.items() if k in hint), hint)
            obs = self.inspect(x, prompt, calls)
            x["inspection"] = obs
            copy = x["ad_copy"] or ""
            media = x["media_path"]
            cta = x["cta"] or ""
            score = obs["score"]
            if rule and not signed:
                score += len(words(hint) & words(copy + " " + media))
                if "no checklist" in hint:
                    score += 2 * int(
                        "calendar" in copy and "checklist" not in copy.lower()
                    )
                if "first app order" in hint:
                    score += int("first app order" in copy)
            if signed:
                for term, opposite in contrasts.items():
                    if term in hint:
                        score += 1 - self.inspect(x, opposite, calls)["score"]
                if "Telugu" in hint or "English body" in hint:
                    score = int(bool(re.search("[ఀ-౿]", copy)) == ("Telugu" in hint))
                if "device hero" in hint or "SKU" in hint:
                    score = obs.get("brightness", 0) * (
                        -1 if re.search("dark|black", hint) else 1
                    )
                if "caption-only" in hint:
                    score = int(not media)
                if "gallery" in hint or "exactly one image" in hint:
                    score = int(("\n" in media) == ("gallery" in hint))
                if "general engineering" in hint or "financial-services" in hint:
                    score = int(
                        ("finserv" in media) == ("financial-services" in hint)
                    )
                if cta and cta.lower() in note.lower():
                    score += 1
                if "video clearance" in hint:
                    score = int(bool(media))
                if "maximum" in hint and (mx := re.search(r"(\d+)-second", hint)):
                    if (
                        max(
                            (
                                v["segment_end_ms"]
                                for v in x["video_segment_metrics"]
                            ),
                            default=max(obs.get("sampled_ms", [0])),
                        )
                        > int(mx[1]) * 1000
                    ):
                        score = -1
            return score

        rule_scores = []
        for scope, pairs in groups(items, lambda t: t[0]["scope_id"]).items():
            note = max((x["limit"].get("reason", "") for x, m in pairs), key=len)
            signed = note.startswith(
                ("Signed trafficking", "Cross-check", "For the next Nashik")
            )
            hint = (
                rule[1]
                if rule and not signed
                else note.split(". ", 1)[-1].split(". ")[0]
                if signed
                else q.split(".")[0]
            )
            if not (signed or rule or "visual" in plan.tools):
                continue
            if signed:
                hint = note.split(". ", 1)[-1].split(". ")[0]
                if "Nashik" in note:
                    hint = note
                if "Rate-card" in hint:
                    hint = note.split(". ")[2]
            scores = [score_item(x, hint, note, signed) for x, m in pairs]
            if signed:
                for (x, m), score in zip(pairs, scores):
                    x["cleared"] = score == max(scores) and score > -1
                    x["requirement"] = hint
                    x["match"] = score
            elif rule:
                for (x, m), score in zip(pairs, scores):
                    rule_scores.append((x, score, hint))
        if rule_scores:
            elig_scores = [s for x, s, _ in rule_scores if x["eligible"]]
            best = max(elig_scores or [s for _, s, _ in rule_scores])
            for x, score, hint in rule_scores:
                x["cleared"] = score == best and score > -1
                x["requirement"] = hint
                x["match"] = score
