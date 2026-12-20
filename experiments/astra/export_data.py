"""Convenience views for local inspection and completion-only SFT. No validation data is exported as training."""

from core import (
    DATA,
    LOCALES,
    hash_file,
    index,
    read,
    require,
    save,
    save_rows,
    uid,
    write,
)
from corpus import DOCS, PAIRS
from evidence import report
from supervision import view_path


def export():
    current = index(DOCS)
    examples = index(view_path("train", "full"))
    pairs = [p for p in read(PAIRS) if p["split"] == "train" and p["track"] == "astra"]
    preview = []
    for domain in LOCALES:
        pair = min(
            (r for r in pairs if r["domain"] == domain), key=lambda p: uid("training-preview", p["id"])
        )
        for identifier in (pair["human_id"], pair["ai_id"]):
            d = current[identifier]
            r = examples[identifier]
            preview.append(
                dict(
                    id=identifier,
                    source_id=pair["source_id"],
                    domain=d["domain"],
                    scope=d["scope"],
                    label=r["answer"],
                    model=d["model"],
                    text=d["text"],
                    explanation=report(r["observations"]),
                    evidence=r["observations"],
                    origin_verified_by="source record" if not d["y"] else "session record",
                )
            )
    save(DATA / "train-preview.json", preview)
    flat = []
    for view in ("full", "matched"):
        for r in read(view_path("train", view)):
            require(
                r["split"] == "train" and r["prompt"].endswith("<|im_start|>assistant\n"), "invalid prompt"
            )
            flat.append(
                dict(
                    id=r["id"],
                    source_id=r["source_id"],
                    view=view,
                    prompt=r["prompt"],
                    completion=r["supervised_analysis"] + r["answer"] + "<|im_end|>",
                    weight=r["source_weight"],
                )
            )
    file = DATA / "train_prompt_completion.jsonl.gz"
    save_rows(file, flat)
    require(len(index(file)) == len(flat), "training export duplicated ids")
    write(
        DATA / "README.md",
        f"""# 文章对照数据

[对照阅读](../dataset.html)　[查看 5 对训练样例](train-preview.json)　[查看数量](counts.json)

历史原文仅供本机研究。`jsonl.gz` 解压后为 UTF-8，每行一条 JSON。题号 `source_id` 关联历史稿、题卡和同题生成稿。文章编号 `id` 对应一份正文。以题目和能识别的署名分组，同一组始终在一个集合中。

| 文件 | 用途 |
| --- | --- |
| `documents.jsonl.gz` | 去重正文。`y=0` 是历史稿，`y=1` 是模型稿。`scope` 区分文章、小说开头、技术说明文字 |
| `pairs.jsonl` | 同题对照。`human_id` 和 `ai_id` 指向两份正文 |
| `sources.jsonl.gz`、`source_index.jsonl` | 历史稿、时间、快照定位与校验值。后一个文件省去正文 |
| `tasks.jsonl` | 不含正文的写作题卡 |
| `astra_session.jsonl`、`astra_pairs.jsonl.gz` | Astra 会话原稿，以及与历史稿配好的对照 |
| `accepted_writers.jsonl.gz` | 通过初筛的输出及生成记录。最终入选名单以 `documents.jsonl.gz` 为准 |
| `revision_requests.jsonl`、`revision_outcomes.jsonl` | 编辑意见、原稿编号、实际改动和改写前后的判别分数 |
| `blind`、`splits` | 按用途拆分的盲测输入和带标签记录 |
| `matched.jsonl.gz` | 取每对稿件开头的等长片段，用于控制长度 |
| `supervised` | 原生思考模式的监督输入、证据摘要和标签，分完整稿和等长片段两组 |
| `train_prompt_completion.jsonl.gz` | {len(flat):,} 条训练记录，已套用分词器对话模板，保留来源权重 |
| `metrics.jsonl.gz`、`reference.json` | 25 项指标实测值及基于训练样本的参考分档 |
| `source_quarantine.json`、`generated_quarantine.json` | 跨集合重复片段及排除记录 |

`train` 用于拟合，`dev` 选择检查点，`cal` 校准分数，`test` 最后评测。完整监督记录合并后不是额外的独立文章。同题的两种输入和多份改稿不能随机拆开重分。

`train_prompt_completion.jsonl.gz` 供导入已有的提示与补全训练工具。直接拼接 `prompt` 和 `completion`，屏蔽提示词损失，不要再套一层聊天模板。复现实验的标签对比损失和来源加权方式请看仓库里的 `train.py` 和 `model.py`。

```python
import gzip, json
with gzip.open("documents.jsonl.gz", "rt", encoding="utf-8") as f:
    row = json.loads(next(f))
print(row["id"], row["domain"], row["split"], row["origin"])
print(row["text"][:400])
```
""".replace("`", chr(96)),
    )
    print("training export", len(flat), hash_file(file), "preview", len(preview))


if __name__ == "__main__":
    export()
