"""No-download regression tests for evidence, isolation, generation and scoring."""

import unittest

from core import CODEX, normalize, sha, size, uid
from corpus import integrity, matched, pair
from evidence import KEYS, evidence, extract, fit, fold, language, report
from generation import diagnostics, strip_markup
from generator import prompt
from measurement import boot, calibrate, probability, score, weights_for
from overlap import check


def fixture():
    docs = []
    for lang in ("zh", "en"):
        for i in range(30):
            k = uid("sample", lang, i)
            for y in [0, 1]:
                text = (
                    "请看看这张老照片，窗台上的书是谁的？\n\n我猜是你借来的。"
                    if lang == "zh"
                    else "A train was just leaving the yard. Who brought the books?\n\nI remember a green book."
                )
                if y:
                    text += (
                        "因此，首先要考虑这一点。" if lang == "zh" else " Therefore, the issue is important."
                    )
                text = normalize(text + str(i))
                docs.append(
                    dict(
                        id=uid(k, y),
                        y=y,
                        lang=lang,
                        source_id=k,
                        group=k,
                        domain="zh-essay" if lang == "zh" else "en-blog",
                        split="train",
                        text=text,
                        units=size(text, lang),
                        text_sha256=sha(text),
                        phase="archive" if not y else "session",
                        model=CODEX if y else None,
                    )
                )
    return docs


class Invariants(unittest.TestCase):
    def test_normalization(self):
        s = normalize("\ufeff甲 乙 \r\n\n 丙，‘丁’。  ")
        self.assertEqual(s, "甲乙\n\n丙，'丁'。")
        self.assertEqual(normalize(s), s)
        self.assertEqual(size("A reader's left-hand glove", "en"), 4)

    def test_blind_writer(self):
        t = dict(id="1", lang="zh", target=1100, domain="zh-essay", topic="井边、夏天", scope="article")
        enriched = dict(t, label="forbidden", text="forbidden", split="unseen", author="forbidden")
        self.assertEqual(prompt(t), prompt(enriched))
        self.assertNotIn("forbidden", str(prompt(enriched)))
        self.assertNotEqual(prompt(t), prompt(t, "revision", "题材", ["意见"]))

    def test_exact_evidence_offsets(self):
        for r in fixture():
            x, c = extract(r["text"], r["lang"], True)
            self.assertEqual(set(x), set(KEYS))
            self.assertEqual(set(c), set(KEYS))
            self.assertEqual(language(r["text"]), r["lang"])
            for k in c:
                for e in c[k]["examples"]:
                    self.assertEqual(e["quote"], r["text"][e["start"] : e["end"]])

    def test_isolation(self):
        d = fixture()
        features = {r["id"]: extract(r["text"], r["lang"])[0] for r in d}
        train = [r for r in d if fold(r["group"]) != 0]
        ref = fit(train, features)
        for r in d:
            if fold(r["group"]) == 0:
                self.assertNotIn(r["group"], ref[r["lang"]]["training_groups"])
                e = evidence(ref[r["lang"]], features[r["id"]])
                a = report(e["observations"])
                self.assertEqual(len(e["observations"]), 3)
                for c in e["observations"]:
                    self.assertIn(c["metric"], a)
                    self.assertIn(str(c["percent"]) + "%", a)
        with self.assertRaises(ValueError):
            fit(train + [dict(train[0], split="test")], features)

    def test_balance(self):
        ds = fixture()
        for r in ds:
            r["pred"] = 0.9 if r["y"] else 0.1
        self.assertAlmostEqual(score(ds, "pred")["auc"], 1)
        self.assertEqual(score([dict(x, pred=0.61) for x in ds], "pred")["auc"], 0.5)
        copies = ds + ds[1::4]
        self.assertAlmostEqual(sum(weights_for(copies)), len(ds))
        self.assertEqual(boot(ds, ["pred"], 25)["pred"]["auc_95"], [1.0, 1.0])
        with self.assertRaises(ValueError):
            calibrate(ds, "pred")
        c = calibrate([dict(r, split="cal") for r in ds], "pred")
        self.assertGreater(probability(0.9, c), probability(0.1, c))

    def test_matching(self):
        d = fixture()
        pairs = [pair(a, b) for a, b in zip(d[::2], d[1::2])]
        integrity(d, pairs)
        units = list(matched(pairs, {r["id"]: r for r in d}))
        for a, b in zip(units[::2], units[1::2]):
            self.assertEqual(a["units"], b["units"])
            self.assertEqual(size(b["text"], b["lang"]), b["units"])
        d[0]["split"] = "dev"
        with self.assertRaises(ValueError):
            integrity(d, pairs)

    def test_passage_leak(self):
        shared = "".join(chr(0x4E00 + i) for i in range(80))
        rows = [
            dict(id="A", text="零" + shared + "零", split="train"),
            dict(id="B", text="新文字" + shared + "又", split="test"),
        ]
        self.assertEqual(check(rows)["longest"], 80)
        rows[1]["split"] = "train"
        self.assertEqual(check(rows)["checks"], 0)

    def test_artifacts(self):
        self.assertEqual(
            strip_markup("# heading\n\nFirst text.\n\nSecond text."), "First text.\n\nSecond text."
        )
        v = fixture()[0]
        issues = diagnostics("作为一个AI，我不能回答", v)["issues"]
        self.assertIn("artifact", issues)

    def test_cross_genre_filter(self):
        from external import eligible

        text = "昨夜小城下了一场急雨，早上开窗便见梨花满地。" * 9
        generated = "梯子在墙角立了好几天，泡在水里的一端有些发黑。" * 8
        ref = dict(lang="zh", human=text)
        row = dict(variants={"m": generated}, audit={"m": {"clipped": False}})
        ok, (length, data) = eligible(ref, row, "m", set())
        self.assertEqual(ok, "eligible")
        self.assertTrue(all(size(s, "zh") == length for s in data))
        from core import canon

        self.assertEqual(eligible(ref, row, "m", {canon(text)[8:80]})[0], "shared_with_train")
        self.assertEqual(eligible(dict(ref, human=text[:107]), row, "m", set())[0], "short")
        row["audit"]["m"]["clipped"] = True
        self.assertEqual(eligible(ref, row, "m", set())[0], "generation_clipped")

    def test_summary_failure_handling(self):
        from discriminator import make_result
        from supervision import target

        docs = fixture()
        features = {r["id"]: extract(r["text"], r["lang"])[0] for r in docs}
        ref = fit(docs, features)
        text = docs[0]["text"]
        x, spans = extract(text, "zh", True)
        row = evidence(ref["zh"], x)
        row.update(lang="zh", text_sha256=sha(text), supervised_analysis=target(row["observations"]))
        cal = dict(slope=1.0, intercept=0.0)
        score = dict(margin=0.0, class_mass=1.0)
        gen = dict(stopped=True, tokens=48, text=row["supervised_analysis"] + "人工")
        normal = make_result(row, spans, cal, score, gen)
        self.assertTrue(normal["free_generation"]["verified"])
        self.assertEqual(normal["decision"], "证据不足")
        for text in ("人工", "<think>\n错误数字\n</think>\n\n模型", gen["text"] + "。"):
            fallback = make_result(row, spans, cal, score, dict(gen, text=text))
            self.assertFalse(fallback["free_generation"]["verified"])
            self.assertEqual(fallback["analysis"], normal["analysis"])
            self.assertEqual(fallback["p_ai"], normal["p_ai"])
            self.assertIn("重算", fallback["source"])

    def test_paragraph_removal(self):
        from discriminator import blocks, warnings

        for n in (1, 2, 5, 8, 19, 31):
            text = "\n\n".join(f"第{i}段。" for i in range(n))
            parts = list(blocks(text))
            self.assertEqual(len(parts), min(n, 8) if n > 1 else 0)
            if n > 1:
                self.assertEqual("\n\n".join(text[a:b] for _, _, a, b, _ in parts), text)
            for first, last, a, b, rest in parts:
                self.assertEqual(rest, normalize(text[:a] + "\n\n" + text[b:]))
                self.assertEqual(len(rest.split("\n\n")), n - (last - first + 1))
        rec = dict(observations=[dict(percent=q) for q in (17, 21, 71)])
        flag, message = warnings(rec, dict(label="模型"), 0.98)
        self.assertTrue(flag)
        self.assertIn("相反", message)
        self.assertFalse(warnings(rec, dict(label="人工"), 0.05)[0])

    def test_units_probe(self):
        from stress import units_only

        for s, lang in [("AI文字，夹了些…数字123。", "zh"), ("Don't you like 3.14? Yes, I do!", "en")]:
            self.assertEqual(size(units_only(s, lang), lang), size(s, lang))


if __name__ == "__main__":
    unittest.main()
