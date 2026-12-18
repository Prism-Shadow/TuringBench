"""Additional 2020 Chinese conversation prompts, selected by the preceding turn alone."""

from __future__ import annotations

import html
import re
from collections import Counter

from .common import RAW, read, row, summarize, uid, write
from .samples_text import HAN, clean, eligible

# Intentionally high-recall context screens. They are not annotations of the reply.
CUES = {
    "empathy": re.compile(
        "难受|失恋|失眠|伤心|生病|不开心|难过|好烦|崩溃|很累|好累|郁闷|委屈|好痛|怕了|好怕|害怕|心酸|心碎|心痛|心疼|要哭|想哭|好惨|哭死|焦虑|不高兴|太累|不舒服|好孤独|眼泪|真的好累"
    ),
    "disagreement": re.compile(
        "同意吗|你说呢|你觉得呢|你觉得[好行]吗|好不好|能不能|可不可以|行不行|对不对|答应我|为什么不|要不要|是不是应该|你可以帮|你就不能|你应该|你必须|你敢不敢|你得给|你得去|必须要"
    ),
    "banter": re.compile(
        "哈哈哈|笑死|笑哭|2333|段子|你真逗|太逗|逗比|笑疯|好搞笑|神回复|好好笑|笑喷|笑趴|笑抽|开玩笑|笑尿|逗我|幽默|笑翻"
    ),
}
AVOID = re.compile(
    r"[A-Za-z]{15,}|[0-9]{5,}|[-~]\d{3,}|[@<>#\[\]{}]|(?:微信|电话|地址|身份证|手机号码|加我|邮箱|转发|红包|抽奖|链接|微博|网页|私信|未成年|小学生|初中|未满|未满十八)"
)


def tidy(t):
    # Recover word-segmented Mandarin. Preserve spaces only between Latin words.
    return clean(re.sub(r"(?<![A-Za-z])\s+|\s+(?![A-Za-z])", "", html.unescape(t)))


def norm(t):
    return re.sub(r"\W+", "", t).casefold()


def extract(limit=1800):
    import heapq

    import pyarrow.parquet as pq

    # Keep the cases with the lowest independent hash, irrespective of lexical quality.
    heaps = {k: [] for k in CUES}
    counts = Counter()
    for name in ["lccc0.parquet", "lccc1.parquet"]:
        serial = -1
        for batch in pq.ParquetFile(RAW / name).iter_batches(batch_size=8192, columns=["dialog"]):
            for msgs in batch.column(0).to_pylist():
                serial += 1
                if len(msgs) < 2:
                    continue
                prev = msgs[-2].replace(" ", "")
                if not 10 <= len(prev) <= 135:
                    continue
                matches = [d for d, pattern in CUES.items() if pattern.search(prev)]
                if len(matches) != 1:
                    continue
                domain = matches[0]
                context = [tidy(t) for t in msgs[-5:-1]]
                answer = tidy(msgs[-1])
                whole = "".join(context) + answer
                if not 8 <= len(answer) <= 94 or not 12 <= sum(map(len, context)) <= 300:
                    continue
                if (
                    not eligible(whole)
                    or AVOID.search(whole)
                    or len(HAN.findall(answer)) < len(answer) * 0.58
                    or len(HAN.findall(whole)) < 0.65 * len(whole)
                ):
                    continue
                last, target = norm(context[-1]), norm(answer)
                if target == last or len(target) < 6 or target in norm("".join(context)):
                    continue
                counts[domain] += 1
                priority = -int(uid("LCCC", name, serial), 16)
                heap = heaps[domain]
                value = (priority, name, serial, context, answer, norm(tidy(msgs[0])))
                if len(heap) < limit * 3:
                    heapq.heappush(heap, value)
                elif priority > heap[0][0]:
                    heapq.heapreplace(heap, value)
    prior = set()
    for path in ("work/text-cases.jsonl.gz", "work/zh-cases.jsonl.gz"):
        prior.update(norm(r["human"]) for r in read(path))
    contexts, records = set(), []
    for domain, heap in heaps.items():
        n = 0
        for _, source, serial, context, answer, start in sorted(heap, reverse=True):
            last, target = norm(context[-1]), norm(answer)
            if target in prior or last in contexts or not start:
                continue
            prior.add(target)
            contexts.add(last)
            ctx = "\n".join("AB"[i % 2] + ": " + m for i, m in enumerate(context))
            role = "AB"[len(context) % 2]
            records.append(
                row(
                    domain,
                    source,
                    uid("lccc-row", source, serial),
                    "lccc:" + start,
                    answer,
                    year=2020,
                    lang="zh",
                    context=ctx,
                    role=role,
                    task="social_zh",
                )
            )
            n += 1
            if n == limit:
                break
    print("context-screened", counts)
    return sorted(records, key=lambda r: r["case"])


if __name__ == "__main__":
    tasks = extract()
    summarize(tasks)
    write("work/social-cases.jsonl.gz", tasks)
