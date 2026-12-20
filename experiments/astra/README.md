# TuringBench 中英文文章对照实验

[实验报告](REPORT.md) · [方法与局限](METHOD.md) · [数据样例](preview.json) · [判别器下载](detector-kit.zip) · [项目介绍](../../docs/route-1.md)

我们从 2022 年前的 905 份历史稿中提取题卡，用 GPT-6.3 Astra、Qwen2.5 和 Qwen3-4B 生成 1,240 篇对照稿，覆盖中文散文、短篇小说、算法教程、英文工程博客和设计提案。文章实验单独计数，不与 Origin24 的 30 域数据相加。

Qwen3-0.6B 经 3 轮 LoRA 微调，在 159 题、488 篇完整稿上的平衡准确率为 95.4%。换成 Qwen3.5 的英文问答，沿用 0.5 阈值只检出 239 份中的 9 份。[跨题材复测](results/external.md)记录了不同生成器和题材下的误差。来源分数不能证明作者身份，也不能代替读者给「AI 味」打分。

## 试一篇文章

先看 [Astra 生成的样稿](examples/sample.txt) 和 [判别结果](examples/result.json)。该样本的前两项统计线索与最终判定方向相反，可以用来了解解释的局限。

下载 [detector-kit.zip](detector-kit.zip) 并解压。工具包内含适配器、校准器、参考统计、推理代码和样稿。另备 Python 3.11 和 [Qwen3-0.6B 基础模型](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，在解压目录的 PowerShell 中运行。把第二行的路径改成基础模型所在目录。

```powershell
python -m pip install -r requirements.txt
$env:TB_ASTRA_BASE = "D:\models\Qwen3-0.6B"
python detect.py --file sample.txt --json --device cpu
python detect.py --file sample.txt --probe
```

可用自己的 UTF-8 文本替换 `sample.txt`。推理在本地进行。默认优先使用 CUDA，也可指定 CPU。`p_ai` 是在两类稿件等权条件下校准的分数。模型启用原生思考模式，生成可核对的证据摘要。程序会重算指标，核验失败时保留失败标记。`--probe` 逐组删段并重新评分，分数变化也会受到上下文和篇幅的影响。

## 读数据

| 文件 | 内容 |
| --- | --- |
| [一组配对](preview.json) | 对应上面的样稿，含双方的标签、体裁、分区和全部统计指标 |
| [文章测量值](features.jsonl.gz) | 2,145 行，每篇一行，`x` 包含 25 个数值，定义见 [evidence.py](evidence.py) |
| [配对关系](supplement/all-pairs.jsonl) | 1,240 对，`human_id` 和 `ai_id` 关联两篇文章的 `id` |
| [剔除偏题后的配对](supplement/pairs-reviewed.jsonl) | 1,236 对，排除了 [4 对已知偏题稿](supplement/topic-exceptions.json)，其余未逐篇人工鉴定 |
| [完整稿判分](results/full_test.jsonl) · [等长片段判分](results/matched_test.jsonl) | 主测试逐条分数，`parent_id` 指向完整稿，`pair_id` 标识同题切片 |
| [主测试指标](results/metrics.json) · [追加复测](supplement/metrics.json) | 训练后追加 42 篇 Astra 稿，单独复测，未计入主测试的 488 篇 |

`y=0` 表示历史稿，`y=1` 表示模型稿。`source_id` 标识同一写作任务。`group` 按可识别的署名或文档分组，整组划入同一 `split`。训练、开发、校准、测试各有 1,186、188、241、530 篇，测试中的 `phase=post_training` 表示追加稿。比较模型时应只用正文测量值作特征，避免把生成模型、来源、阶段等元数据当作输入。

以下命令在仓库根目录运行。第一段只用 Python 标准库，按编号读取一对稿件的段长变异系数。

```python
import gzip
import json
from pathlib import Path

root = Path("experiments/astra")
with gzip.open(root / "features.jsonl.gz", "rt", encoding="utf-8") as f:
    docs = {r["id"]: r for r in map(json.loads, f)}
with (root / "supplement/all-pairs.jsonl").open(encoding="utf-8") as f:
    pair = json.loads(next(f))
for side in ("human_id", "ai_id"):
    doc = docs[pair[side]]
    print(side, doc["domain"], doc["x"]["para_spread"])
```

## 复算分数

```sh
python -m pip install numpy scipy scikit-learn
python experiments/astra/verify_public.py
python -m pip install torch
python -m unittest discover -s experiments/astra -p test_experiment.py
```

复核脚本检查配对和分区，使用保存的分数重算主测试、等长切片、简化输入和追加复测的指标。各题等权，每题内人类和模型两类也等权。脚本不需要 GPU、原文或基础模型。它只能核对已发布的分数和汇总表。

[生成器](generator.py)、[单篇改稿](write_one.py)、[训练](train.py)和[判别器](discriminator.py)的代码一并提供。完整训练依赖研究用历史档案、会话稿、模型权重及中间文件。受限历史原文、含原文的对读页及训练序列未发布。已有研究档案的读者可参看[本地流程](LOCAL.md)和[实验步骤](METHOD.md)。
