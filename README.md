# TuringBench

TuringBench 比较人和 AI 在同类任务中的表现。小说续写用同一段上文，海报排版用同一张底图和同一份文案。

主研究覆盖 30 个领域，共 162,252 对样本。人类作品和操作记录取自 2022 年以前的档案。

[项目介绍](docs/route-1.md) · [两页说明 PDF](docs/TuringBench.pdf) · [中英文文章实验](experiments/astra/README.md) · [判别工具包](experiments/astra/detector-kit.zip)

## 中英文文章实验

905 篇历史稿与 1,240 篇生成稿组成 1,240 对，其中 102 篇由 GPT-6.3 Astra 写作。可以[看一对文章的测量值](experiments/astra/preview.json)，也可以[对照生成样稿](experiments/astra/examples/sample.txt)和[判别器给出的证据](experiments/astra/examples/result.json)。

微调的 Qwen3-0.6B 在五类文章的 488 篇主测试稿上取得 95.4% 的平衡准确率。换成 Qwen3.5 生成的英文问答，沿用原阈值只检出 239 份中的 9 份。[实验报告](experiments/astra/REPORT.md)列出了分题材结果和误判情况。读者感受到的「AI 味」另做真人盲测。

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
