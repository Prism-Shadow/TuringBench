"""Score the released Origin24 text subset. Python 3.10+, standard library only."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "test.jsonl": "67889843f98abf20a9fff6445a476208b28dfb1ec270215b7233c2ebf8462b68",
    "key.jsonl": "ddfee94e3319c8a6c8dd615c9a57a099bc7c2581929cb6a20a497ed2091e3557",
}
SIZES = {"fiction": 237, "architecture": 219, "technical-blog": 151}


def objects(path, digest=None):
    data = path.read_bytes()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name} 校验失败，请恢复原始文件和换行格式")
    lines = data.decode("utf-8-sig").split("\n")
    if not lines[-1]:
        lines.pop()
    for i, line in enumerate(lines, 1):
        try:
            item = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path.name} 第 {i} 行 JSON 无效") from exc
        if not isinstance(item, dict):
            raise TypeError(f"{path.name} 第 {i} 行须为 JSON 对象")
        yield item


def get_key(folder=HERE):
    inputs, labels = [objects(folder / name, digest) for name, digest in DIGESTS.items()]
    key = {}
    pairs = defaultdict(set)
    for i, (sample, label) in enumerate(zip(inputs, labels, strict=True), 1):
        d, case, y = label["domain"], label["case"], label["y"]
        if (
            label["line"] != i
            or d != sample["domain"]
            or d not in SIZES
            or not case
            or type(y) is not int
            or y not in (0, 1)
            or y in pairs[d, case]
        ):
            raise ValueError(f"答案表第 {i} 行与试题不匹配或重复")
        pairs[d, case].add(y)
        key[i] = d, case, y
    counts = {d: sum(domain == d for domain, _ in pairs) for d in SIZES}
    if counts != SIZES or any(ys != {0, 1} for ys in pairs.values()):
        raise ValueError("答案表缺少完整配对")
    return key


def predictions(path, key):
    out = {}
    for i, row in enumerate(objects(path), 1):
        n = row.get("line")
        if type(n) is not int or n not in key or n in out:
            raise ValueError(f"预测文件第 {i} 行的 line 越界、重复或不是整数")
        result = row.get("result")
        if "error" in row or ("score" in row) == ("result" in row):
            raise ValueError(f"line={n} 需要一条有效的 score 或 result.probability")
        if "result" in row:
            if not isinstance(result, dict) or result.get("domain", key[n][0]) != key[n][0]:
                raise ValueError(f"line={n} 的 result 无效或领域不匹配")
            p = result.get("probability")
        else:
            p = row["score"]
        if type(p) not in (int, float) or not 0 <= p <= 1 or not math.isfinite(p):
            raise ValueError(f"line={n} 缺少 [0,1] 范围内的有限数值概率")
        out[n] = p
    missing = key.keys() - out.keys()
    if missing:
        raise ValueError(f"缺少 {len(missing)} 条预测，首个缺失 line={min(missing)}")
    return out


def win(human, model):
    return (model > human) + 0.5 * (model == human)


def metrics(pairs):
    human = [v[0] for v in pairs.values()]
    model = [v[1] for v in pairs.values()]
    auc = fmean(win(h, m) for h in human for m in model)
    paired = fmean(win(v[0], v[1]) for v in pairs.values())
    brier = fmean((p - y) ** 2 for pair in pairs.values() for y, p in pair.items())
    return auc, paired, brier


def main():
    parser = argparse.ArgumentParser(description="对 607 对公开文本的来源概率进行评测")
    parser.add_argument("predictions", type=Path, help="JSONL 预测文件")
    args = parser.parse_args()
    try:
        key = get_key()
        scores = predictions(args.predictions, key)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    groups = {d: defaultdict(dict) for d in SIZES}
    for line, (d, case, y) in key.items():
        groups[d][case][y] = scores[line]
    results = {d: metrics(rows) for d, rows in groups.items()}
    results["macro"] = tuple(map(fmean, zip(*results.values())))
    print("domain            pairs       AUC     paired      Brier")
    for d, (auc, paired, brier) in results.items():
        print(f"{d:<16} {SIZES.get(d, sum(SIZES.values())):>6} {auc:9.6f} {paired:10.6f} {brier:10.6f}")


if __name__ == "__main__":
    main()
