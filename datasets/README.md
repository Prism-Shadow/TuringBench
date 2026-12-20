# TuringBench 数据集

中英文文章专项实验另有 [2,145 篇的测量值、1,240 对配对记录和复算方法](../experiments/astra/README.md)。可先看[一组样例](../experiments/astra/preview.json)。该实验与下列主研究分开统计。

[按领域看样本量和字段](DOMAINS.md) · [对照原文和图表](../examples/origin24/README.md) · [导入 PenguinHarness](../packages/README.md) · [下载目录 JSON](catalog.json)

## 选哪份数据

| 数据 | 总对数 | 可以拿来做什么 |
|---|---:|---|
| `features` | 162,252 | 用 30 个领域的测量值训练或测试来源检测器。加 `--core` 只取[原工作簿](../01_domains/domains.xlsx)的 24 域，共 79,261 对 |
| `text` | 4,179 | 直接读小说、技术博客和架构文档的历史原文及模型续写 |
| `charts` | 21 | 比较同数据的两种图表设计。只有外部集 |
| `genres` | 7,417 | [另外六种英文体裁](../research/origin24/GENRES.md)的测量值。每题只取 `primary` 选定的一个生成版本 |

一对含一份历史记录和一份模型输出。`text` 和 `charts` 已计入 `features`。英文体裁单列，[36 域计数研究](../research/origin24/model/counts/dataset.json)另有筛选条件。各表不能直接相加。受限原件没有随仓库发布。[来源与限制](../research/origin24/SOURCES.md) · [更严格的年代筛选](../research/origin24/PERIOD.md)

## 读一对原始记录

在仓库根目录运行下面的 Python 代码，可以看到同一段上文、历史下文和模型续写。用 `case` 可在同领域的测量表里找到对应记录。主表中 `x[0]` 是人类侧，`x[1]` 是模型侧。

```python
import gzip
import json
from pathlib import Path

index = json.loads(Path("datasets/catalog.json").read_text(encoding="utf-8"))
path = index["tracks"]["text"]["fiction"]["data"]
with gzip.open(path, "rt", encoding="utf-8") as f:
    row = next(r for line in f if (r := json.loads(line))["lang"] == "zh")
for field in ("case", "split", "context", "human", "ai"):
    print(field, row[field])
```

## 试跑文本检测

在仓库根目录用 Python 3.12 运行。导出和评分只用标准库，输出请选新目录。

```sh
python datasets/bench.py list
python datasets/bench.py export text test outputs/text-test
```

得到 1,214 条随机打散的输入。给检测器的只有 `inputs.jsonl`，每行含 `domain` 和 `text`。预测文件每行写一个 JSON 对象，`line` 从 1 开始，`score` 是 0 到 1 之间的模型来源概率。下面两行只示范格式。

```jsonl
{"line":1,"score":0.72}
{"line":2,"score":0.16}
```

自己的检测器写完全部预测后运行评分命令。若已[安装仓库的统计模型](../examples/origin24/README.md#测试自己的检测器)，可先用第一条命令生成预测。

```sh
python -m turingbench.origin --engine reference --batch outputs/text-test/inputs.jsonl --out outputs/predictions.jsonl
python datasets/score.py outputs/text-test outputs/predictions.jsonl
```

评分器按领域报告 AUC、同题排对率 `paired` 和概率均方误差 `brier`。前两项越高越好，同分计半。Brier 越低越好。`macro` 对各领域等权。漏行、重复行和越界分数会报错。上述统计模型在公开文本子集上的复算结果分别为 0.9593、96.60% 和 0.0726，不能外推到其它领域。

## 换领域或分区

```sh
python datasets/bench.py export features train outputs/core-train --core
python datasets/bench.py export features test outputs/all-test
python datasets/bench.py export features test outputs/poster-test --domain poster
python datasets/bench.py export charts external outputs/charts
python datasets/bench.py export genres dev outputs/news-dev --domain news
```

- `train` 用于训练，`dev` 用于选模型，`cal` 用于校准概率，`test` 用于最终测试，`external` 单独报告。保留原始分组，不重新随机拆分。`features test` 有 29,596 对，其中工作簿 24 域有 12,097 对。
- 数值输入为 `domain` 和 `values`，按 `columns.json` 中该领域的顺序读列。图表输入为 `domain` 和 `image`，图片路径相对导出目录。给模型提供对应列说明或 `images/`，一次只评一份材料。图表中有 9 对相同 PNG。
- `private/key.jsonl` 存行号、题号、领域和来源。`y=0` 为历史记录，`y=1` 为模型输出。仅训练时使用训练标签。评测时隔离 `private/` 与原仓库。文本和图表的出处在 `private/credits.jsonl`，转发时保留署名、`SOURCE.md` 及 `notices/`。
- `manifest.json` 记录分区、领域、原始版本、数量和 SHA-256。导出的 `score.py` 可独立使用。运行 `python datasets/bench.py verify` 可逐条核对目录、分组、历史年份、字段和文件校验值。

## 训练材料和创作题

[微调数据](../research/origin24/sft/README.md)含跨域测量、原文、逐段材料和中文计数说明。`catalog.json` 的 `sft` 列出文件与行数。多行可能来自同一题。

[1,200 道创作题](../02_questions/README.md)有自己的训练、验证、测试划分（720 / 240 / 240）。仍在等人工审核，其中 300 道行为题目前只有环境规格。用下面的命令导出带题面和量规的本地草稿，保留 `draft` 状态。早期的 [36 道原型题](../tasks/)单独留存。

```sh
python datasets/briefs.py outputs/briefs
python datasets/briefs.py outputs/fiction-preview --domain fiction --split val
```
