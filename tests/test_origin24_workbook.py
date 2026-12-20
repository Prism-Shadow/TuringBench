"""Check saved Excel values and links against the inputs, without needing desktop Excel."""

import csv
import json
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import pytest

STUDY = Path(__file__).resolve().parents[1] / "research" / "origin24"
PATH = STUDY / "output" / "Origin24-results-zh.xlsx"
RESULTS = STUDY / "results"
TABS = [
    "研究概览",
    "原表问题",
    "任务差异",
    "识别表现",
    "迁移检查",
    "样本分区",
    "年代依据",
    "句尾试验",
    "依据稳定性",
    "证据监督",
    "同题多稿",
    "计数说明",
    "逐域结论",
    "咨询复测",
    "文字形式",
]
GENERATOR = {"主任务生成器": "ai", "GLM-4 9B": "glm9", "Ministral 14B": "ministral14", "Qwen3.5 9B": "qwen9"}
ARCHIVE = {"英文教材": "d2l-en", "中文教材": "d2l-zh", "2018 故事": "wp2018", "中文咨询": "crosswoz"}


def records(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def result(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def number(value):
    return pytest.approx(float(value), abs=1.1e-9)


@pytest.fixture(scope="module")
def tabs():
    with ZipFile(PATH) as z:
        assert z.testzip() is None
        assert all(k.endswith((".xml", ".rels")) and "externalLinks" not in k for k in z.namelist())
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        assert [s.get("name") for s in wb.findall(".//{*}sheet")] == TABS
        return [ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")) for i in range(1, len(TABS) + 1)]


@pytest.fixture(scope="module")
def cells(tabs):
    output = []
    for sheet in tabs:
        grid = {}
        for c in sheet.findall(".//{*}c"):
            assert c.get("t") != "e"
            v = c.findtext("{*}v")
            formula = c.findtext("{*}f")
            if formula:
                assert "#REF!" not in formula and v is not None
                if formula.startswith("HYPERLINK"):
                    assert formula.startswith(('HYPERLINK("https://', 'HYPERLINK("http://'))
                    assert formula.endswith('","' + v + '")')
            if v is not None:
                grid[c.get("r")] = float(v) if c.get("t") == "n" else v
        output.append(grid)
    return output


def line(grid, r, cols):
    return [grid[f"{c}{r}"] for c in cols]


def test_native_tables_panes_and_selector(tabs, cells):
    with ZipFile(PATH) as z:
        for i, end in enumerate(
            [
                "H32",
                "Q205",
                "Q92",
                "N68",
                "P38",
                "K60",
                "Q32",
                "K20",
                "M18",
                "S68",
                "U44",
                "O32",
                "V22",
                "U195",
            ],
            1,
        ):
            table = ET.fromstring(z.read(f"xl/tables/table{i}.xml"))
            assert table.get("ref") == table.find("{*}autoFilter").get("ref") == f"B8:{end}"
            assert table.find("{*}tableStyleInfo").get("name") == "TableStyleLight1"
            pane = tabs[i].find(".//{*}pane")
            assert pane.get("state") == "frozen"
            assert pane.get("topLeftCell") == ("E9" if i == 3 else "D9")
        chart = ET.fromstring(z.read("xl/drawings/charts/chart1.xml"))
        assert [item.text for item in chart.findall(".//{*}f")] == [
            f"'研究概览'!${c}$8:${c}$11" for c in "BJBL"
        ]
    validation = tabs[0].find(".//{*}dataValidation")
    assert validation.get("sqref") == "B29" and validation.get("type") == "list"
    labels = validation.findtext("{*}formula1").strip('"').split(",")
    assert len(labels) == 13 and labels[0] == cells[0]["B29"] == "全部文字"
    assert set(labels[1:]) == {cells[4][f"B{r}"] for r in range(9, 69)}
    for r in range(31, 35):
        for col in "CDEFG":
            expression = tabs[0].findtext(f".//{{*}}c[@r='{col}{r}']/{{*}}f")
            assert "$B$29" in expression and f"$B{r}" in expression


def test_all_historical_sources_and_counts(tabs, cells):
    home, scope, _, _, _, splits, dates, *_ = cells
    for i, entry in enumerate(records("coverage"), 9):
        assert line(scope, i, "BCDEFGH") == [i] + [
            entry[k] for k in ("label", "family", "question", "measured", "limit", "domain")
        ]
    policies = result("period/selection")["policies"]
    assert {splits[f"O{i}"] for i in range(9, 39)} == set(policies["all"]["pairs"]) - {
        "combined",
        "core",
        "extra",
    }
    for i in range(9, 39):
        domain = splits[f"O{i}"]
        s, a = (policies[policy]["pairs"][domain] for policy in ("all", "archive"))
        assert line(splits, i, "DEFGH") == [
            s["splits"].get(k, 0) for k in ("train", "dev", "cal", "test", "external")
        ]
        assert line(splits, i, "IJKLMN") == [
            s["pairs"],
            a["pairs"],
            a["splits"]["test"],
            s["groups"],
            s["split_groups"]["test"],
            s["pairs"] - a["pairs"],
        ]
    sources = {(s["label"], s["collection"], int(s["pairs"])): s for s in records("collections")}
    assert len(sources) == 52
    for i in range(9, 61):
        s = sources.pop(tuple(line(dates, i, "BCF")))
        assert line(dates, i, "DEFGH") == [
            int(s[k]) for k in ("first_year", "last_year", "pairs", "test", "test_groups")
        ]
        assert dates[f"E{i}"] < 2022
        assert line(dates, i, "IJK") == [s[k] for k in ("grouping", "scope", "date_basis")]
        link = tabs[6].findtext(f".//{{*}}c[@r='C{i}']/{{*}}f")
        assert (
            s["homepage"]
            if not s["homepage"].startswith("../")
            else "/02_questions/writing/personal-essay/public"
        ) in link
    assert not sources
    assert line(home, 12, "CDEF") == [24, 79261, 77908, 12097]
    assert line(home, 14, "CDEFGH") == [30, 162252, 160866, 29596, 197, 120]


def test_all_measures_and_headline_examples(cells):
    home, _, metrics, *_ = cells
    by_key = {(s["domain"], s["key"]): s for s in records("outcomes")}
    by_label = {}
    for i in range(9, 206):
        s = by_key.pop(tuple(line(metrics, i, "QP")))
        assert line(metrics, i, "CD") == [s["label"], s["measure"]]
        by_label[(s["measure"], s["label"])] = s
        assert line(metrics, i, "EFGHIJKLNO") == [
            number(s[k])
            for k in ("n", "groups", "human", "ai", "diff", "lower", "upper", "q", "group_mean", "ai_higher")
        ]
        flag = "证据不足" if float(s["q"]) >= 0.05 else "模型较高" if float(s["diff"]) > 0 else "模型较低"
        assert metrics[f"M{i}"] == flag
    assert not by_key
    for i in range(20, 26):
        s = by_label[tuple(line(home, i, "BC"))]
        assert line(home, i, "DEFH") == [number(s[k]) for k in ("n", "human", "ai", "q")]
        assert home[f"G{i}"] == pytest.approx(100 * (float(s["ai"]) - float(s["human"])), abs=1e-8)


def test_reader_scores_and_generator_changes(cells):
    home, _, _, readers, transfer, *_ = cells

    def scores(s):
        return [
            s["real"],
            s["groups"],
            number(s["auc"]),
            *map(number, s["interval"]["auc"]),
            number(s["coverage"]),
            number(s["issued_fpr"]),
            number(s["issued_tpr"]),
        ]

    texts = set(result("languages/by-language")["domains"])
    ids = set(result("period/selection")["policies"]["all"]["pairs"]) - {"combined", "core", "extra"}
    required = {(d, k) for d in ids for k in ("跨域微调", "统计对照")} | {
        (d, k) for d in texts for k in ("原文微调", "文字复核")
    }
    for i in range(9, 93):
        d, k = line(readers, i, "QD")
        required.remove((d, k))
        if k == "文字复核":
            (s,) = [
                m
                for m in result(f"short-text/{d}")["scores"]
                if m["engine"] == "review" and m["split"] == "test" and m["view"] == "native"
            ]
        else:
            kind = {"跨域微调": "lora", "统计对照": "reference", "原文微调": "direct"}[k]
            panel = result(f"direct/{d}" if k == "原文微调" else f"domains/{d}")
            (s,) = [
                m
                for m in panel
                if m["kind"] == "main" and m["split"] == "test" and m.get("engine", kind) == kind
            ]
        assert line(readers, i, "FGHIJKLMNOP") == scores(s) + [
            number(s["brier"]),
            number(s["ece"]),
            number(1 - s["coverage"]),
        ]
    assert not required
    for r in range(8, 15):

        def relevant(i):
            return readers[f"D{i}"] == "跨域微调" and (
                r == 14 or (readers[f"E{i}"] == "原表" if r == 12 else readers[f"B{i}"] == home[f"B{r}"])
            )

        assert line(home, r, "IJKL") == [
            number(statistics.mean(readers[f"{c}{i}"] for i in range(9, 93) if relevant(i))) for c in "HKLM"
        ]
    seen = set()
    for i in range(9, 69):
        source, label, d = line(transfer, i, "CDN")
        key = "held-" + d if source == "主测试" else ARCHIVE[source]
        pair = (key, GENERATOR[label])
        assert pair not in seen
        seen.add(pair)
        panel = result(f"text-transfer/assessment/{key}")["test" if source == "主测试" else "external"]
        (s,) = [
            m for m in panel if m["engine"] == "review" and m["model"] == pair[1] and m["view"] == "native"
        ]
        assert line(transfer, i, "EFGHIJKLM") == scores(s) + [number(s["model_as_human"])]
    for r in range(31, 35):
        rows = [i for i in range(9, 69) if line(transfer, i, "CD") == ["主测试", home[f"B{r}"]]]
        assert len(rows) == 12
        assert home[f"C{r}"] == sum(transfer[f"E{i}"] for i in rows)
        assert line(home, r, "DEFG") == [
            number(statistics.mean(transfer[f"{c}{i}"] for i in rows)) for c in "GJKL"
        ]
        if r > 31:
            (i,) = [i for i in range(9, 69) if line(transfer, i, "CD") == ["中文咨询", home[f"I{r}"]]]
            assert line(home, r, "JKL") == line(transfer, i, "GLM")


def test_endpoint_audit_and_shared_homepage_selector(tabs, cells):
    home, endings = cells[0], cells[7]
    data = result("ending/summary")
    sides = {"历史稿": "human", "生成稿": "ai"}
    seen = set()
    fields = ("changed", "opposite", "bare_model", "stop_model", "both_model")
    for i in range(9, 33):
        raw = endings[f"Q{i}"]
        side = sides[endings[f"C{i}"]]
        assert (raw, side) not in seen
        seen.add((raw, side))
        d = data["by_domain"][raw]
        n = d["pairs"]
        v = d[side]["values"]
        assert line(endings, i, "DEFG") == [n, d["groups"], number(v["bare"]), number(v["stop"])]
        assert line(endings, i, "HIJK") == [
            number(100 * v[k]) for k in ("change", "absolute", "reader", "calibration")
        ]
        assert line(endings, i, "LMNOP") == [round(n * v[k]) for k in fields]
    assert len(seen) == 24
    for r in (46, 47):
        side = sides[home[f"B{r}"]]
        macro = data["macro"][side]["values"]
        q = data["pooled"]
        assert line(home, r, "CDEFG") == [
            q["pairs"],
            number(macro["bare"]),
            number(macro["stop"]),
            number(macro["change"] * 100),
            number(macro["absolute"] * 100),
        ]
        assert line(home, r, "HIJKL") == [round(q["pairs"] * q[side]["values"][k]) for k in fields]
        for c in "CDEFGHIJKL":
            expr = tabs[0].findtext(f".//{{*}}c[@r='{c}{r}']/{{*}}f")
            assert "$B$29" in expr and "句尾试验" in expr


def test_retraining_explanations_and_supervision_control(cells):
    sheet, controls = cells[8:10]
    stats = result("stability")["panels"]["refit"]["domains"]
    for r in range(9, 21):
        d = stats.pop(sheet[f"K{r}"])
        m = d["metrics"]
        first = m["first_given_agreement"]
        aside = m["disjoint_given_agreement"]
        flip = m["changed_fragment_sign"]
        assert line(sheet, r, "CDEFGHIJ") == [
            d["items"],
            first["eligible"],
            first["total"],
            number(first["estimate"]),
            aside["total"],
            number(aside["estimate"]),
            flip["total"],
            number(flip["estimate"]),
        ]
    assert not stats
    stats = result("supervision/summary")
    for i in range(9, 19):
        k = controls[f"M{i}"]
        d = stats["macro"].pop(k)["average"]
        a, b = d["constant"], d["evidence"]
        effect = stats["simultaneous"]["results"][k]
        lo, hi = effect["ci"]
        assert line(controls, i, "EFGHI") == [
            number(a["auc"]["estimate"]),
            number(b["auc"]["estimate"]),
            number(effect["estimate"]),
            number(lo),
            number(hi),
        ]
        assert line(controls, i, "JKL") == [
            "较高" if lo > 0 else "较低" if hi < 0 else "区间含零",
            number(a["brier"]["estimate"]),
            number(b["brier"]["estimate"]),
        ]
    assert not stats["macro"]


def test_same_question_rankings_and_homepage_selection(tabs, cells):
    home, grid = cells[0], cells[10]
    matches = {k: result("matched/" + k) for k in ("review", "counts")}
    mapping = {"读文复核": "review", "计数说明": "counts"}
    lenses = {"原长全题": "native", "原长共同题": "matched", "等长共同题": "equal"}
    expected = {
        (e, a, v)
        for e, y in matches.items()
        for a in y["archives"]
        for v in (("native",) if e == "counts" else ("native", "matched", "equal"))
    }
    for i in range(9, 69):
        key, view, a = mapping[grid[f"C{i}"]], lenses[grid[f"D{i}"]], grid[f"S{i}"]
        expected.remove((key, a, view))
        group = matches[key]["archives"][a]
        t = group["meta"]
        x = group["held" if t["external"] else "all"][view]
        c = x["counts"]
        assert grid[f"E{i}"] == ("新档案" if t["external"] else "域内")
        assert line(grid, i, "FGHIJKLMNOPQR") == [
            x["n"],
            x["groups"],
            len(t["models"]),
            c["all_above"],
            number(c["all_above"] / x["n"]),
            c["mixed"],
            c["opposite"],
            c["abstained"],
            c["human_flag"],
            c["complete"],
            number(c["complete"] / x["n"]),
            *map(number, x["interval"]["complete"]),
        ]
    assert not expected
    for i in range(54, 58):
        v = matches[mapping[home[f"B{i}"]]]["macro"]["all"][lenses[home[f"C{i}"]]]
        c, e = v["counts"], v["estimates"]
        assert line(home, i, "DEFGHIJKL") == [
            v["n"],
            c["all_above"],
            number(e["all_above"]),
            c["mixed"],
            c["abstained"],
            c["complete"],
            number(e["complete"]),
            c["human_flag"],
            c["opposite"],
        ]
        for col in "DEFGHIJKL":
            equation = tabs[0].findtext(f".//{{*}}c[@r='{col}{i}']/{{*}}f")
            assert "$B$29" in equation and "同题多稿" in equation


def test_count_reader_against_frozen_summary(cells):
    d = result("counts/summary")["domains"]
    grid = cells[11]
    for i in range(9, 45):
        domain = d.pop(grid[f"U{i}"])
        a = domain["test"]
        v, z = a["chinese"], a["evidence"]
        assert line(grid, i, "DE") == [a["pairs"], a["groups"]]
        assert line(grid, i, "FGHIJKLMNO") == list(
            map(
                number,
                [
                    a["simple"]["auc"],
                    v["auc"],
                    a["difference"]["auc"],
                    *a["difference"]["interval"]["auc"],
                    v["brier"],
                    v["coverage"],
                    v["fpr"],
                    v["tpr"],
                    v["reverse"],
                ],
            )
        )
        assert (grid[f"P{i}"] == "开放判读") == (not domain["restrictions"]["chinese"])
        q = z["greedy"]
        assert line(grid, i, "QRST") == [number(z["exact"]), q["n"], q["exact"], number(q["exact"] / q["n"])]
    assert not d


def test_both_examples_and_reading_notes_for_each_workbook_question(tabs, cells):
    d = result("field-guide")
    grid = cells[12]
    for i in range(9, 33):
        entry = d.pop(grid[f"O{i}"])
        assert line(grid, i, "BCDE") == [entry[k] for k in ("row", "label", "summary", "review")]
        assert grid[f"B{i}"] == i and grid[f"C{i}"] == cells[1][f"C{i}"]
        for x, names in zip(entry["comparison"], ["FGHI", "JKLM"], strict=True):
            assert line(grid, i, names) == [
                x["name"] + "\n" + x["values"],
                x["n"],
                x["groups"],
                number(x["q"]),
            ]
        link = tabs[12].findtext(f".//{{*}}c[@r='N{i}']/{{*}}f")
        assert entry["more"] in link
    assert not d


def test_service_retest_measures_and_ties(cells):
    history = result("text-transfer/service/summary")["studies"]
    traces = result("text-transfer/service/trace")["studies"]
    tab = cells[13]
    seen = set()
    for i in range(9, 23):
        panel = {"全部会话": "all", "严格去重": "strict"}[tab[f"B{i}"]]
        key = tab[f"V{i}"]
        seen.add((panel, key))
        section = history[panel]
        scores = section["versus_human"][key]["scores"]
        q = scores["native"]
        human = q["by_human"]
        machine = q["by_model"]
        hist = section["responses"][key]
        tr = traces[panel][key]["readable"]
        assert line(tab, i, "EF") == [section["n"], section["groups"]]
        assert line(tab, i, "GHIJK") == list(
            map(number, [q["auc"], *q["interval"]["auc"], scores["auto"]["auc"], scores["prefix"]["auc"]])
        )
        assert line(tab, i, "LMNOP") == [machine[k] for k in ("model", "human", "uncertain")] + [
            human["model"],
            hist["hit"],
        ]
        assert line(tab, i, "QRSTU") == list(
            map(
                number,
                [
                    hist["hit"] / section["n"],
                    tr["case"]["mean"]["win"],
                    tr["case"]["mean"]["raw_win"],
                    hist["median_chars"],
                    tr["staff"]["mean"]["win"],
                ],
            )
        )
    assert len(seen) == 14
    for i in range(67, 70):
        key = GENERATOR[cells[0][f"I{i}"]] + "-standard"
        q = history["all"]["versus_human"][key]["scores"]["native"]
        assert line(cells[0], i, "JKL") == [number(q["auc"]), q["by_model"]["model"], q["by_model"]["human"]]


def test_format_and_character_controls_references(cells):
    data = result("form/report")
    tab = cells[14]
    metrics = ("shape", "characters", "direct", "review")
    seen = set()
    for i in range(9, 196):
        panel, model = line(tab, i, "TU")
        kind = {"原长全题": "native", "原长共同题": "matched", "等长共同题": "equal"}[tab[f"E{i}"]]
        seen.add((panel, kind, model))
        cohort = data["cohorts"][panel][kind]
        record = cohort["models"][model]
        assert line(tab, i, "FG") == [cohort["n"], cohort["groups"]]
        assert line(tab, i, "HIJK") == [number(record[m]["auc"]["estimate"]) for m in metrics]
        assert line(tab, i, "OPQR") == [number(record[m]["brier"]["estimate"]) for m in metrics]
        d = record["direct-characters"]["auc"]
        assert line(tab, i, "LMN") == list(map(number, [d["estimate"], *d["interval"]]))
    assert len(seen) == 187
    for i in range(66, 70):
        key = GENERATOR[cells[0][f"B{i}"]]
        info = data["average"]["native"]
        assert cells[0][f"C{i}"] == info["n"]
        assert line(cells[0], i, "DEFG") == [
            number(info["models"][key][m]["auc"]["estimate"]) for m in metrics
        ]
