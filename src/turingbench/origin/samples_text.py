"""Select historical writing and dialogue. Only local files contain passages or conversations.

Run in the working data directory after fetch. The detector never reads the provenance fields.
"""

from __future__ import annotations

import csv
import gzip
import html
import io
import json
import re
import tarfile
import unicodedata
import zipfile
from collections import defaultdict

from .common import RAW, RELEASE, ROOT, read, rng, row, summarize, uid, write

SPACE = re.compile(r"\s+")
HAN = re.compile(r"[\u3400-\u9fff]")
URL = re.compile(r"(?:https?://|www\.|[\w.-]+@[\w.-]+\.\w{2,})|\b[0-9][0-9 /.-]{8,}[0-9]\b", re.I)
# Exclude material unsuitable for the local generation tasks. Only numeric measurements are shared.
EXCLUDE = re.compile(
    r"(?i)\b(?:exploit|malware|password|payload|firearms?|pistols?|rifles?|grenades?|ammunition|bullets?|bombs?|"
    r"attack|naked|erotic|porn|rape|suicid\w*|kill(?:ed|ing|s)?|murder\w*|"
    r"gun[s]?|weapons?|antibod\w*|viruses|bacteria\w*|pathogen\w*|genome\w*|"
    r"sexual\w*|sex|nudes?|nsfw|credit card|ip address)\b|"
    r"(?:手枪|炸药|射击|炸弹|自杀|强奸|色情|暴露|武器|病原|基因|病毒|枪支|血腥|裸露|漏洞|恶意软件|口令|密码)"
)


def clean(text):
    s = unicodedata.normalize("NFC", html.unescape(str(text))).translate(
        str.maketrans(
            {
                "\u3000": " ",
                "\u200b": "",
                "\ufeff": "",
                "’": "'",
                "‘": "'",
                "“": '"',
                "”": '"',
                "…": "...",
                "–": "-",
                "—": "-",
                "‑": "-",
            }
        )
    )
    s = SPACE.sub(" ", s).strip()
    s = re.sub(r"\s+([,.:;!?])(?=\s|$)", r"\1", s)
    s = re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", s)
    return s


def eligible(*strings):
    s = " ".join(strings)
    return not (URL.search(s) or EXCLUDE.search(s) or "�" in s or "<|" in s or "\0" in s)


def zitems(source, pattern):
    with zipfile.ZipFile(RAW / source) as z:
        for f in sorted(z.namelist()):
            name = f.split("/", 1)[-1]
            if re.search(pattern, name) and not f.endswith("/"):
                yield name, z.read(f).decode("utf-8-sig", errors="replace").replace("\r\n", "\n")


def strip_markup(t):
    t = re.sub(r"\[\d+?\]|\[\^\w+\]|!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", t)
    t = re.sub(r"</?[^<>]{1,80}>|(:[a-z]+:)?\x60+|[*]{1,2}", "", t)
    return clean(t)


def candidates(content, lang, technical=False):
    """Generate context -> next paragraph pairs without handing the completion to the generator."""
    lo, hi = (76, 216) if lang == "zh" else (220, 660)
    previous = ""
    for i, paragraph in enumerate(content):
        if technical and (
            re.search(r"^(\s*(#|>|/|\x60\x60|\[|\* |[-+]\s|\.{1,2} |:|!|=|---|\$)|\s{4,})", paragraph)
            or re.search(r"\n[=-]{3,}\s*$", paragraph)
        ):
            previous = ""
            continue
        p = strip_markup(paragraph) if technical else clean(paragraph)
        if lang == "zh":
            p = re.sub(r"(?<=[。？！」：；，、]) +", "", p)
        if not eligible(p) or len(p) < 10 or re.search(r"[\[\]{}|]|(?:_){2,}|[=]{2,}", p):
            previous = ""
            continue
        if lang == "zh" and len(HAN.findall(p)) < 0.55 * len(p):
            previous = ""
            continue
        if lang == "en" and len(re.findall("[A-Za-z]", p)) < 0.55 * len(p):
            previous = ""
            continue
        sentences = re.split(
            r"(?<=[。！？])(?=[^」』\"'])" if lang == "zh" else r'(?<=[.!?])\s+(?=[A-Z"\x27])', p
        )
        sep = "" if lang == "zh" else " "
        cur = ""
        for k, sentence in enumerate(sentences):
            if len(cur) + len(sentence) > hi and cur:
                previous, cur = cur, ""
            if len(previous) < lo // 2:
                previous = (previous + sep + sentence).strip()
                continue
            cur = (cur + sep + sentence).strip()
            if lo <= len(cur) <= hi and re.search(r"""[.!?。！？][」』"')]*$""", cur):
                ctx = previous[-hi:]
                if len(previous) > hi and lang == "en":
                    ctx = ctx.partition(" ")[2]
                if eligible(ctx, cur) and ctx and cur != ctx:
                    yield f"{i}.{k}", ctx, cur
                previous, cur = cur, ""
        if cur:
            previous = cur


def excerpts(domain, source, doc, group, year, lang, paragraphs, limit, technical=False, **extra):
    pool = list(candidates(paragraphs, lang, technical))
    rng("paragraph", source, doc).shuffle(pool)
    for key, ctx, y in pool[:limit]:
        yield row(
            domain,
            source,
            f"{doc}#{key}",
            group,
            y,
            year=year,
            lang=lang,
            context=ctx,
            task="continue",
            **extra,
        )


def literature():
    import pyarrow.parquet as pq
    from opencc import OpenCC

    conv = OpenCC("t2s").convert
    frozen = RELEASE / "sources" / "books.jsonl.gz"
    if frozen.exists():
        catalog = {r["Text#"]: r for r in read(frozen)}
    else:
        with gzip.open(RAW / "pg.csv.gz", "rt", encoding="utf-8-sig") as fh:
            catalog = {r["Text#"]: r for r in csv.DictReader(fh) if r["Issued"] < "2022"}
    for src in ("pg19.parquet", "pg19test.parquet"):
        for batch in pq.ParquetFile(RAW / src).iter_batches(batch_size=16):
            for record in batch.to_pylist():
                number = record["url"].rstrip("/").split("/")[-1]
                meta = catalog.get(number)
                if not meta or "en" != meta["Language"] or "fiction" not in meta["Subjects"].lower():
                    continue
                author = meta["Authors"].split(";")[0].lower()
                if not author or "various" in author or "anonymous" in author:
                    continue
                pars = record["text"].replace("\r", "").split("\n\n")
                pars = pars[len(pars) // 10 : 9 * len(pars) // 10]
                yield from excerpts(
                    "fiction", src, number, "book:" + author, int(meta["Issued"][:4]), "en", pars, 7
                )
    for path in sorted((RAW / "pg").glob("*.txt")):
        meta = catalog[path.stem]
        author = meta["Authors"].split(";")[0].lower()
        if not author or "anonymous" in author:
            author = "book-" + path.stem
        if path.stem in ("25242", "25346"):
            continue  # Prose poetry and polemical texts are outside this comparison.
        if path.stem == "25271":
            continue  # Already sampled from the repository. Avoid double counting.
        text = path.read_text(encoding="utf-8-sig")
        text = text.split("*** START", 1)[-1].split("*** END")[0]
        text = conv(text[len(text) // 12 : 11 * len(text) // 12])
        paragraphs = re.split(r"\n(?:[ \t]*\n|[ \t\u3000]{2,})", text)
        yield from excerpts(
            "fiction",
            "pg/" + path.name,
            path.stem,
            "book:" + author,
            int(meta["Issued"][:4]),
            "zh",
            paragraphs,
            21,
        )
    base = ROOT / "02_questions/writing/personal-essay/public"
    for ref in sorted(base.glob("pub-*/reference.txt")):
        rec = json.loads(ref.with_name("record.json").read_text(encoding="utf-8"))
        src = rec["source"]
        author = "book:lu, xun, 1881-1936" if src["author"] == "鲁迅" else "essay:" + src["author"]
        text = conv(ref.read_text(encoding="utf-8"))
        yield from excerpts(
            "personal-essay",
            "public-001",
            rec["id"],
            author,
            int(src["publication_date"][:4]),
            "zh",
            text.splitlines(),
            12,
        )


def posts():
    # Use adults only, one first-person post per blogger. Discard all demographic columns.
    with zipfile.ZipFile(RAW / "blogs.zip") as z:
        files = sorted(n for n in z.namelist() if n.endswith(".xml") and int(n.split(".")[2]) >= 18)
        rng("blogs").shuffle(files)
        count = 0
        for f in files:
            text = z.read(f).decode("utf-8", errors="replace")
            posts = re.findall(r"<post>\s*(.+?)</post>", text, re.S)
            rng(f).shuffle(posts)
            for post in posts:
                p = clean(post)
                if not (400 <= len(p) <= 2500) or "urllink" in p.lower() or not eligible(p):
                    continue
                if (
                    re.search(r"[<>]|\d{5,}|(?:\d[ .-]){3,}", p)
                    or len(re.findall(r"\b(I|my|we|our)\b", p, re.I)) < 3
                ):
                    continue
                choices = list(candidates([p], "en"))
                if choices:
                    k, ctx, target = rng("post", f).choice(choices)
                    yield row(
                        "personal-essay",
                        "blogs.zip",
                        uid("post", f, post, k),
                        "blog:" + f.split(".")[0],
                        target,
                        year=2004,
                        lang="en",
                        context=ctx,
                        task="continue",
                    )
                    count += 1
                    break
            if count >= 2500:
                break


def tech():
    # Only natural-language blocks. Group by first author where provided and document otherwise.
    for source, pattern, year in [
        ("peps.zip", r"pep-\d{4}\.txt$", 2021),
        ("rfc.zip", r"^text/[^/]*\.md$", 2021),
        ("swift.zip", r"^proposals/[^/]*\.md$", 2021),
        ("rustblog.zip", r"posts/\d{4}-.*\.md$", 2021),
        ("go.zip", r"^_content/blog/[^/]+\.md$", 2021),
    ]:
        for f, content in zitems(source, pattern):
            blog = source in ("go.zip", "rustblog.zip")
            match = re.search(
                r"(?mi)^(?:\* )?(?:authors?|by):\s*(?:- )?\[?([^\n,;<(\]]{2,65})", content[:1250]
            )
            author = clean(match[1].lower().strip(" \"'")) if match else ""
            group = "tech:" + (author or (source + "/" + f))
            text = re.sub(r"(?ms)^---\n.*?\n---\n", "", content, count=1)
            text = re.sub(r"(?ms)^\x60{3}.*?^\x60{3}", "\n", text)
            yield from excerpts(
                "technical-blog" if blog else "architecture",
                source,
                f,
                group,
                year,
                "en",
                re.split(r"\n\s*\n", text),
                5 if blog else 3,
                technical=True,
            )
    for f, content in zitems("weekly.zip", r"docs/issue-\d+\.md$"):
        topic = re.search(r"^## 本周话题[^\n]+\n(.*?)(?:^## |\Z)", content, re.S | re.M)
        if not topic:
            continue
        pars = [
            strip_markup(p) for p in topic[1].splitlines() if p and not p.startswith(("!", ">", "[", "#"))
        ]
        # One author. Put all such issues in a separate source transfer set.
        yield from excerpts(
            "technical-blog", "weekly.zip", f, "weekly:ruan", 2021, "zh", ["".join(pars)], 3, split="external"
        )


def copywriting():
    with (RAW / "ad.json").open(encoding="utf-8") as fh:
        for ix, line in enumerate(fh):
            # Hash sample before looking at wording. Sort keys to keep equivalent briefs together.
            if int(uid("ad", ix)[:6], 16) % 22:
                continue
            rec = json.loads(line)
            ctx, y = clean(rec["content"]), clean(rec["summary"])
            if not eligible(ctx, y) or not 58 <= len(y) <= 194 or ctx.count("#") < 3:
                continue
            key = "|".join(sorted(ctx.split("*")))
            yield row(
                "copywriting",
                "ad.json",
                ix,
                "ad:" + key,
                y,
                year=2019,
                lang="zh",
                context=ctx,
                task="describe",
            )


def localization():
    from bs4 import BeautifulSoup

    for date in [2018, 2019, 2020]:
        src = f"wmt{str(date)[-2:]}.tgz"
        with tarfile.open(RAW / src) as t:

            def extract(suffix):
                member = next(f for f in t.getnames() if f.endswith(f"/newstest{date}-enzh-{suffix}.sgm"))
                doc = BeautifulSoup(t.extractfile(member).read().decode(), "html.parser")
                return {
                    (d["docid"], s["id"]): clean(s.get_text())
                    for d in doc.find_all("doc")
                    if d.get("origlang") == "en"
                    for s in d.find_all("seg")
                }

            en, zh = extract("src.en"), extract("ref.zh")
            for (doc, seg), ctx in en.items():
                y = zh.get((doc, seg), "")
                if not eligible(ctx, y) or not 55 <= len(ctx) <= 390 or len(HAN.findall(y)) < 14:
                    continue
                yield row(
                    "localization",
                    src,
                    f"{doc}/{seg}",
                    f"wmt:{date}:{doc}",
                    y,
                    year=date,
                    lang="zh",
                    context=ctx,
                    task="translate",
                )


def turns(messages, speakers):
    ids = {}
    return "\n".join(
        f"{ids.setdefault(w, chr(65 + len(ids) % 26))}: {text}" for text, w in zip(messages, speakers)
    ), ids


def dialog(domain, source, loc, group, year, lang, context, response, role, task):
    y = clean(response)
    if not eligible(context, y) or len(context) < 15 or len(context) > 1050:
        return
    if not 8 <= len(y) <= 235 or re.search(r"[@<>]|\d{6,}", context + y):
        return
    yield row(domain, source, loc, group, y, year=year, lang=lang, context=context, role=role, task=task)


def dialogue():
    with tarfile.open(RAW / "ed.tgz") as t:
        conv = defaultdict(list)
        for r in csv.DictReader(
            io.TextIOWrapper(t.extractfile("empatheticdialogues/train.csv"), encoding="utf-8")
        ):
            conv[r["conv_id"]].append(r)
    for key, messages in conv.items():
        if len(messages) < 2:
            continue
        a, b = messages[:2]
        if a["speaker_idx"] == b["speaker_idx"] or a["utterance_idx"] != "1" or b["utterance_idx"] != "2":
            continue
        # The situation description is never provided, only what the listener actually heard.
        yield from dialog(
            "empathy",
            "ed.tgz",
            uid(key),
            "listener:" + b["speaker_idx"],
            2019,
            "en",
            "A: " + clean(a["utterance"].replace("_comma_", ",")),
            b["utterance"].replace("_comma_", ","),
            "B",
            "respond",
        )
    for key, d in json.loads((RAW / "mustard.json").read_text(encoding="utf-8")).items():
        if d["sarcasm"] is not True or not d["context"]:
            continue
        context, ids = turns([clean(s) for s in d["context"][-6:]], d["context_speakers"][-6:])
        # The first field denotes program, followed by a clip number.
        yield from dialog(
            "banter",
            "mustard.json",
            key,
            "sarcasm:" + key.split("_")[0],
            2019,
            "en",
            context,
            d["utterance"],
            ids.get(d["speaker"], chr(65 + len(ids))),
            "irony",
        )
    groups = defaultdict(list)
    with (RAW / "meld.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            groups[r["Dialogue_ID"]].append(r)
    for key, items in groups.items():
        for i, r in enumerate(items):
            if i < 2 or r["Emotion"] not in ("joy", "surprise"):
                continue
            ctx, ids = turns(
                [clean(d["Utterance"]) for d in items[max(0, i - 5) : i]],
                [d["Speaker"] for d in items[max(0, i - 5) : i]],
            )
            group = "friends:" + r["Season"] + ":" + r["Episode"]
            yield from dialog(
                "banter",
                "meld.csv",
                f"{key}/{i}",
                group,
                2019,
                "en",
                ctx,
                r["Utterance"],
                ids.get(r["Speaker"], chr(65 + len(ids))),
                "sitcom",
            )
    with zipfile.ZipFile(RAW / "daily.zip") as z:
        lines = z.read("train/dialogues_train.txt").decode("utf-8").splitlines()
        for i, line in enumerate(lines):
            messages = [
                clean(re.sub(r"\s+['’]\s*([mst]|re|ve|d|ll)\b", r"'\1", m, flags=re.I))
                for m in line.split("__eou__")
                if m.strip()
            ]
            for j in range(1, len(messages)):
                if not re.search(
                    r"^(no[,!. ]|i (?:do not|cannot|disagree|can't|don't|won't|wouldn't)|"
                    r"(i'm |i am )?(?:sorry|afraid)|but |absolutely not|not really|never[!. ,]|"
                    r"that(?:'s| is) not|you (?:can't|shouldn't))",
                    messages[j],
                    re.I,
                ):
                    continue
                ctx, ids = turns(messages[max(0, j - 4) : j], [k % 2 for k in range(max(0, j - 4), j)])
                yield from dialog(
                    "disagreement",
                    "daily.zip",
                    f"{i}/{j}",
                    f"daily:{i}",
                    2017,
                    "en",
                    ctx,
                    messages[j],
                    ids.get(j % 2, "B"),
                    "disagree",
                )
                break
    for f, content in zitems("kdconv.zip", r"^data/(film|travel|music)/train.json$"):
        for i, conversation in enumerate(json.loads(content)):
            texts = [clean(r["message"]) for r in conversation["messages"]]
            if len(texts) < 7:
                continue
            j = rng("kd", f, i).randrange(5, len(texts))
            ctx, ids = turns(texts[j - 5 : j], [k % 2 for k in range(j - 5, j)])
            group = "kd:" + str(conversation["name"])
            yield from dialog(
                "context-recall",
                "kdconv.zip",
                f"{f}/{i}/{j}",
                group,
                2020,
                "zh",
                ctx,
                texts[j],
                ids[j % 2],
                "continue_chat",
            )


def select():
    import itertools

    from rapidfuzz.fuzz import ratio

    limits = {"copywriting": 3600, "localization": 3550, "empathy": 3100}
    pools = defaultdict(list)
    for item in itertools.chain(literature(), posts(), tech(), copywriting(), localization(), dialogue()):
        pools[item["domain"]].append(item)
    selected = []
    # De-duplicate human responses globally and contexts within task, before generating comparisons.
    seen, prompts = set(), set()
    for domain, pool in sorted(pools.items()):
        rng("select", domain).shuffle(pool)
        n = 0
        for r in pool:
            y = re.sub(r"[\W_]+", "", r["human"].casefold())
            context = re.sub(r"[\W_]+", "", r["context"].casefold())
            if not y or not context or y in seen or (domain, context) in prompts:
                continue
            if ratio(y, context) > 90:
                continue
            selected.append(r)
            seen.add(y)
            prompts.add((domain, context))
            n += 1
            if n >= limits.get(domain, 5000):
                break
    return sorted(selected, key=lambda r: r["case"])


if __name__ == "__main__":
    selected = select()
    summarize(selected)
    write("work/text-cases.jsonl.gz", selected)
