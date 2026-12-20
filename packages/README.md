# 在 PenguinHarness 里做对照题

下载一个 ZIP，在自进化工作台的「导入评估集」中上传原文件。先用 12 题试跑。包内已带题目、答案和评分规则，不用另下数据或安装 TuringBench 模型。若提示覆盖同名评估集，请先备份旧评测记录。

| 下载 | 题数 | 每题看什么 |
|---|---:|---|
| [文本试用包](https://raw.githubusercontent.com/Prism-Shadow/TuringBench/work/three-stage-pipeline/packages/turingbench-text-mini-test.zip) | 12 | 小说、架构文档、科技博客各 4 对，取自下方 607 题 |
| [公开文本测试集](https://raw.githubusercontent.com/Prism-Shadow/TuringBench/work/three-stage-pipeline/packages/turingbench-text-test.zip) | 607 | 同一段上文的两份续写 |
| [跨域测量题](https://raw.githubusercontent.com/Prism-Shadow/TuringBench/work/three-stage-pipeline/packages/turingbench-features-test.zip) | 30 | 每个领域一题，每题 5 对测量值，共 150 对 |
| [外部图表题](https://raw.githubusercontent.com/Prism-Shadow/TuringBench/work/three-stage-pipeline/packages/turingbench-charts-external.zip) | 21 | 两张使用相同数据和坐标字段的 PNG，需要能读图的模型 |

[先看一道小说题](turingbench-text-mini-test/CASE-001-fiction/statement/README.md) · [核对答案和出处](turingbench-text-mini-test/CASE-001-fiction/rubric/README.md) · [文件校验值](SHA256SUMS)

## 怎么评

判断哪一侧由模型生成，答 `A` 或 `B`。展示的材料完全相同则答 `=`。一题 100 分，跨域题每组 20 分。21 对图表中有 9 对文件相同，150 对测量值中有 14 对数值相同。比较来源辨别能力时，建议把相同项的表现另列。

试用包与文本测试集有重叠，试跑后若调整过模型，须披露重叠。跨域题从每个领域的测试集固定抽取 5 个不同来源组，适合检查流程。需要统计结论时请用[完整分区和单份评分器](../datasets/README.md)。两种任务的分数不能互换。

只让作答模型接触 `statement/`。每道题的 `rubric/` 供评审使用，带标准答案、记录编号、固定版本的来源链接及适用的署名和许可。公开题库无法防止事先查题。评测时请隔离答案、仓库和网络访问。转发请保留[来源及许可](../research/origin24/data/readable/README.md)。

## 包的结构

按 [PenguinHarness 的任务约定](https://github.com/Prism-Shadow/penguin-harness-community/blob/main/rfcs/RFC-0001-benchmark.md)和 [RSI 工作台 0.2.1 的导入格式](https://github.com/Prism-Shadow/penguin-harness-rsi-platform/blob/v0.2.1/docs/format.md)组织。`published` 表示本仓库提供可导入版本，未提交到上游题库。每题默认运行一次，结果留在工作台。

```text
turingbench-text-mini-test/
  benchmark_config.toml
  CASE-001-fiction/
    task_config.toml
    statement/README.md
    rubric/README.md
```

仓库平铺展示[试用包](turingbench-text-mini-test/)，其余包按相同结构压缩保存。用 Python 3.12 在仓库根目录运行第一条命令可从原始记录逐题核验。第二条会把所有包及其内容写入新目录。

```sh
python datasets/penguin.py
python datasets/penguin.py outputs/penguin --expand
```
