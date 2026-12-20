# 看一对小说续写

《牛郎織女傳》里，金郎留下一封信走了。同一句上文，原书让老仆把信交给金成，模型让风卷起了信纸。

**上文**

> 老仆欲上前拖住，此时金郎吃了仙丹，已有半仙之体，老仆何能追及。自此金郎一去，永无会面之日，惟有遗书道谢而已，那马氏虐待于他，后来自有报应。

**原书下文**

> 众人追赶多时，忽然见牛大少爷回来，见老仆追得气喘吁吁的，立足问其情由。老仆别无他言，即把遗书递与金成。金成接在手中一看，大吃一惊。要看下回，后事自然明白。

**Qwen3-4B-Instruct-2507 续写**

> 夜风掠过荒径，残月如钩，金郎身影渐隐于雾中，蹄声已杳。老仆立于原地，手中旧信被风卷起，字迹模糊，唯余一句："善念不灭，终有归途。"

历史选段来自[电子版第 27217 号](https://www.gutenberg.org/ebooks/27217)，目录署名 Zhu, Mingshi。2008 年是电子版收录年份。节选、文字规整和使用条件见[来源说明](../../research/origin24/data/readable/README.md)。

## 在数据里找这一题

下载 [viewer.html](viewer.html) 用浏览器打开，第一题就是这个片段。点「测量值」或「原始 JSON」切换视图。「微调样例」能跳到同领域的一道训练题。

用题号 `0845145fb13db2e7d6429b61` 可以查到两种记录。文件用 gzip 压缩，解压后每行是一个 JSON 对象。

- [正文](../../research/origin24/data/readable/fiction.jsonl.gz)的 `context` 是上文，`human` 和 `ai` 分别是两段下文，`prompt` 是模型接到的续写要求。
- [测量表](../../research/origin24/data/fiction.jsonl.gz)的 `x[0]` 是原文，`x[1]` 是模型稿。按[字段顺序](../../research/origin24/data/schema/fiction.json)，两段正文各有 77 和 65 个字符，引号各有 0 和 2 个。

这道题在 `test` 分区。把两段下文分别交给默认读文模型，指定小说、假定两类各占一半，本次得到的模型来源估计分别是 33.4%（证据不足）和高于 99.9%（疑似模型生成）。单题读数不能说明整体准确率。

## 测试自己的检测器

这组测试用公开留出文本中的 607 对，含小说 237 对、算法与架构文档 219 对、技术博客 151 对。它衡量检测器能否区分两类来源，不评价续写质量。

在仓库根目录用 Python 3.12 运行，无需安装第三方包。输出目录须尚未存在。

```sh
python examples/origin24/prepare.py outputs/origin24-demo
```

1. 把 `test.jsonl` 中的 1,214 条文本逐条交给检测器。输入只有 `text` 和 `domain`，顺序已打乱。不要用测试题调参。
2. 将模型来源概率写到 `predictions.jsonl`，每行形如 `{"line":1,"score":0.7}`。行号从 1 开始，对应测试文件里的位置。每行都要给出 0 到 1 之间的数。
3. 在仓库根目录运行 `python outputs/origin24-demo/score.py predictions.jsonl`。

评分程序按领域输出 AUC、同题排对率和 Brier 分数，最后给出三域等权平均。排对率只比较同一题的两稿，模型稿得分更高算对，平分计半次。Brier 越低，概率与标签越接近。

### 用仓库自带的统计模型试跑

在仓库根目录运行。已装好 [Origin24](../../research/origin24/README.md#试一份材料) 的环境可跳过安装命令。结果文件请使用新文件名。

```sh
python -m pip install -e ".[origin]"
python -m turingbench.origin --engine reference --batch outputs/origin24-demo/test.jsonl --out outputs/origin24-demo/results.jsonl
python outputs/origin24-demo/score.py outputs/origin24-demo/results.jsonl
```

本次统计模型的三域平均 AUC 为 0.9593，同题排对率为 96.60%，Brier 为 0.0726。换用微调模型时，按[安装说明](../../research/origin24/README.md#试一份材料)准备权重，把 `reference` 改成 `review`，另取一个结果文件名。上述成绩仅适用于这个公开子集。

`key.jsonl` 保存题号和标签，`y=0` 对应历史稿，`y=1` 对应模型稿。请把答案和出处留在评分端。分享时保留 `credits.jsonl`、`SOURCE.md` 和 `notices/`。
