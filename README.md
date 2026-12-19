# TuringBench

TuringBench 比较人和 AI 在同类任务中的表现。小说续写用同一段上文，海报排版用同一张底图和同一份文案。

主研究覆盖 30 个领域，共 162,252 对样本。人类作品和操作记录取自 2022 年以前的档案。

## 看数据

[对照《牛郎織女傳》原文和 AI 续写](examples/origin24/README.md) · [按领域下载数据](datasets/DOMAINS.md) · [数据来源](research/origin24/DATA.md) · [研究结果](research/origin24/README.md)

下载[数据浏览器](examples/origin24/viewer.html)，用浏览器打开即可对照 4,179 对文本和 21 对图表，查看测量值和原始 JSON。想自己猜哪份出自人手，可以试试[同题盲看](research/origin24/explorer.html)。

## 用模型分析自己的材料

Windows 用户可[下载本分支](https://github.com/Prism-Shadow/TuringBench/archive/refs/heads/work/three-stage-pipeline.zip)并解压。装好 [uv](https://docs.astral.sh/uv/) 后，双击 `research/origin24/setup.cmd`，首次下载约 3.32 GB 的基础权重。以后双击同目录下的 `start.cmd`，在「素材分析」里粘贴文字或选择文件。

模型会给出 AI 生成的概率估计和判断依据。证据不足时会明确提示。分数不能证明作者身份。[其他系统与命令行用法](research/origin24/README.md#试一份材料)

在 Codex 里用 [`$turingbench-review`](.agents/skills/turingbench-review/SKILL.md) 可以对读两版稿件。[看 16 份模型稿改写前后的分数](examples/origin24/edits/CASES.md) · [先盲读再看结果](examples/origin24/edits/README.md)

## 跑评测

用 PenguinHarness 可以先试 [12 道文本题](packages/README.md)，也可以[直接看第一题](packages/turingbench-text-mini-test/CASE-001-fiction/statement/README.md)。

[导出数据并测试自己的检测器](datasets/README.md) · [复算研究结果](research/origin24/REPRODUCE.md) · [微调数据](research/origin24/sft/README.md)

另有 [1,200 道候选题](02_questions/README.md)待人工审核。出题、审核和早期实验见[协作记录](PIPELINE.md)。
