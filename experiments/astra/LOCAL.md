# TuringBench 文章对照实验

输入一篇中文或英文文章，查看模型稿概率、可核对的文字证据和反向线索。实验覆盖散文、小说、算法教程、工程博客和设计提案。旧版数据和模型原样保留。

## 先看数据

以下文件由完整实验在本地输出目录生成，公开仓库不含历史正文。双击 `all-2145.html`，可以按体裁、批次、用途和生成模型筛选。`astra-102.html` 单独展示本次 Codex 会话写的 102 篇稿件和对应历史稿。主数据集先有 60 篇 Astra 稿，另有 42 篇在训练后追加。原文只供本机研究，转发前请逐份核对授权。

想看训练数据长什么样，打开 `data\train-preview.json`。每类各一对，包含正文、证据和来源标签。`data\README.md` 列出全部文件和读取方法。单篇判别可独立使用 `detector-kit.zip`，基础模型需另备。

合并后的正文和配对分别是 `supplement\all-documents.jsonl.gz` 和 `supplement\all-pairs.jsonl`。校核发现有四对偏题，按题目比较内容时可以用移除这四对后的 `supplement\pairs-reviewed.jsonl`。余下样本未经逐篇人工鉴定。原始主库仍可在 `dataset.html` 浏览。

`dataset-local.zip` 包含本地研究文本、训练记录和评测结果。请勿公开转发其中的历史原文。`experiment-code.zip` 是实验源码，按仓库布局解压至 `experiments\astra`。`detector-kit.zip` 可单独使用，内附安装说明、模型适配器和一篇示例。

## 运行

从仓库根目录打开 PowerShell。本机使用已有的 Python 环境和离线权重。

```powershell
$py = "..\lab\.venv\Scripts\python.exe"
$exp = "experiments\astra"
$out = "..\outputs\TuringBench-Astra"

# 判别自己的文章。把示例路径换成 UTF-8 纯文本即可。
& $py "$exp\discriminator.py" --file "$out\examples\sample.txt"

# 输出包含证据位置和校验状态的 JSON
& $py "$exp\discriminator.py" --file "$out\examples\sample.txt" --json

# 依次删去一组段落，重算证据与概率，最多八组
& $py "$exp\discriminator.py" --file "$out\examples\sample.txt" --probe --json

# 用本地模型写一篇文章，改一次，比较两次判别结果
& $py "$exp\write_one.py" --domain zh-essay --topic "傍晚停电，老街修表铺的师傅从柜台下面摸出一只旧手电" --units 650 --edits 1
```

检测可以加 `--device cpu`。批量生成和训练使用 CUDA。移动目录时可设置 `TB_ASTRA_LAB` 和 `TB_ASTRA_OUT`。前者包含 `models`，后者包含 `model`、`data` 和 `results`。

## 怎么读结果

- 概率来自微调后的 Qwen3-0.6B，在独立校准集上按人工稿、模型稿各占一半校准。实际使用中的来源比例和文体可能不同。
- 思考模式用 Qwen3 原生开关启用，训练目标是可复算的证据摘要。会先让模型自行写出分析和标签，逐项核对。校验失败时显示重算内容，保留失败标记。评分始终用核验过的分析前缀，避免模型抄错数字影响分数。
- 同档模型稿占比表示参考库里的统计关联。它和整篇文章的来源概率含义不同。诊断线索不能证明作者用了 AI，也无法单独评价内容质量。
- 前两条统计线索都与模型分数相反时，`leading_cues_conflict` 为真。`--probe` 另存删段后的分数，删段会改变语境和篇幅，不能把差值理解为单段写作来源的证明。
- `write_one.py` 用本机 Qwen2.5-1.5B 写稿。Astra 稿保存在 `data\astra_session.jsonl` 和 `supplement\astra-extra.jsonl`，由本次 `gpt-6.3-astra` 会话直接写成。脚本不会把本地模型的输出标成 Astra。
- 单篇试写时，改稿与旧稿相似度达到 95% 或触发格式检查，最多重试两次，依次只保留短摘录、只保留题材和反馈。重试不按判别分数挑稿。核对人物、情节和事实是否保留，示例见 `examples\writer-round.json`。
- 跨题材时误差可能很大。英文问答曾大量漏判，论文摘要也有误报。请结合原始写作记录复核。

实验做法见 [METHOD.md](METHOD.md)。本轮数量、成绩与误判案例见结果目录里的 `REPORT.md`。
