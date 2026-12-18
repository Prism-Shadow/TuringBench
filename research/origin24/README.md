
# Origin24 · 人类与模型作品对照研究

[中文研究报告](REPORT.md) · [PDF](output/pdf/Origin24-report-zh.pdf) · [Excel](output/Origin24-results-zh.xlsx) · [逐题结论](FINDINGS.md) · [年代与稳健性](HISTORICAL.md) · [覆盖范围](COVERAGE.md) · [分析自己的材料](#试一份材料) · [模型与权重](MODEL.md) · [复算](REPRODUCE.md) · [逐文件核对](REPLICATION.md)

**这份作品哪里值得复核？有多少根据怀疑它由模型生成？** 前者看任务有没有做好，后者看来源线索和历史对照。读者可以先[盲看成对作品](explorer.html)，再[复查误判](evidence.html)，也可以在本机分析新材料。下载 HTML 原文件后用浏览器打开，离线页面只重放已保存的结果。

本次提交包含主研究、五套微调权重及已复算的增补结果。另有扩展实验正在运行，已完成和待核对项目列在[独立目录复算记录](REPLICATION.md)。如需复算这一版的已有结果，使用 `python -m turingbench.origin.replicate --available`。

## 哪些问题重复出现

| 任务 | 本次看到的问题 | 适用边界 |
|---|---|---|
| [资料问答](GROUNDING.md) | 1,200 个原文没有答案的问题中，三款模型各有 306、536、564 次仍然作答 | 英文阅读理解，按指令给出指定的弃答标记才算弃答 |
| [产品文案](BRIEFS.md) | 扣掉题面已有措辞后，其他商品稿也用过的长短语占比，人类为 1.62%，四组模型为 3.43% 至 20.02% | [同题复核](CONSISTENCY.md)也发现，科技博客里，模型在同一篇内重复更少 |
| [海报排字](VISUAL.md) | 字与背景的亮度差过小，历史排版占 1.09%，重排后占 8.61% | 固定同图、同字、字体和字号，未评整幅作品的美感 |
| [新闻导语](LEADS.md) | 在 499 篇同题新闻上，历史读者指出歪曲正文的比例，四款早期模型比人类高 14.43 至 17.77 个百分点 | 换成“补充了原文没提的信息”，结论就有变化 |
| [操作与协作](BEHAVIOR.md) | 抄写首次出错后再走 12 步，仍有错配的比例从 24.66% 升到 31.75% | 该模型是本次训练的操作策略。不同系统的结果分开统计 |

[逐题结论](FINDINGS.md)按工作簿的顺序，列出每个问题的两项历史对照、解读和对一件作品的复核建议。[完整结果表](results/outcomes.csv)列出全部 197 项主要比较，包含无明确差异和模型表现更好的情形。只有任务目标能支持的差异才作为缺点讨论。**来源分数不能代替质量判断。**

## 对照和领域

**需要只取年代证据较强的材料，建议使用 [archive-plus 的 161,082 对](EARLY_LINKS.md#逐对核查和导出)。** [用这批材料重算](HISTORICAL.md)，197 项主要指标中有 118 项在多重比较校正后显示差异。结合三版资料、每组等权与逐组剔除，按更保守的标准有 92 项通过。它们也包括模型做得更好和暂时不能评价优劣的项。

人类对照要求有 2022 年之前的历史依据。一对是共享任务、素材或匹配条件的一份历史对照和一份模型产物。同一个人或作品可能提供多个窗口。

| 范围 | 配对数 | 留出测试对 | 用途 |
|---|---:|---:|---|
| [原工作簿](../../01_domains/domains.xlsx)的 24 域 | 79,261 | 12,097 | 行为、社交、视觉、写作各六项 |
| 六个扩展域 | 82,991 | 17,499 | 微型图像、普通照片、语音、编程、学术摘要和问答 |
| 主研究 30 域 | **162,252** | **29,596** | 110,170 个分组键。模型变体、转码和改写不重复计入 |
| [加强年代核验的子集](PERIOD.md) | 160,866 | 29,369 | 主研究的子集，含原表 77,908 对 |
| [补查旧网址的历史子集](EARLY_LINKS.md) | 161,082 | 29,420 | 在上一行基础上找回 216 对，含原表 78,124 对 |
| [中文计数说明版](COUNTS.md)的 36 域 | 168,254 | 30,587 | 从 160,866 对再减 29 对，加入六类英文写作 |

这些范围有重叠，不能相加。原工作簿里部分问题只测到一部分能力，如 PPT 只检查单页布局。[逐行对应表](COVERAGE.md)列出实测范围、分母和局限。原仓库的候选题与评审状态保持独立。另有[六类英文写作](GENRES.md)的 7,417 份历史片段、222,017 个生成版本。每题只有一个生成版本进入计数版的主对照。

## 来源模型能判断多少

| 版本和条件 | 排序 AUC | 明确判定 | 人类误报 |
|---|---:|---:|---:|
| [跨域微调](MODEL.md)，原表 24 域 | 0.7894 | 39.97% | 2.00% |
| [中文计数说明](COUNTS.md)，原表 24 域，采用加严的历史对照 | 0.7519 | 26.97% | 1.90% |
| [默认读文复核](TRANSFER.md)，已知领域的 12 个文字域 | 0.9662 | 66.57% | 0.66% |

[遮掉具体文字再试](FORM.md)。同样的 7,335 道读文测试题上，只看字符类型与标点的 AUC 也有 0.9024。换到另一批中文咨询，对 Qwen3.5 的 AUC 降至 0.0398。格式会随材料来源一起变。

各领域等权。明确判定指给出人类或模型方向的比例，误报以全部人类稿为分母。各行材料或任务范围不同。[中英文分列](LANGUAGE.md)另报各语言的实际分母。换题库、生成器或处理方式，分数可能反向。在[另一批中文咨询](TRANSFER.md)中，默认复核对一款生成器的 AUC 只有 0.199，370 条生成回复中 250 条被判得更像人类。[另取 1,200 段咨询复测](SERVICE.md)，同一生成器的 AUC 为 0.175，826 条生成回复被判得更接近人类。此类咨询不应根据分数归因。

[中文计数说明](COUNTS.md)用 51,516 条材料微调，先出示正反线索，再估计来源。逐件核对数值之后才展示。关闭校正，864 份留出抽查中有 580 份按要求写对两行。**遇到陌生模型，低分也可能漏掉大量生成稿。** 1,084 份 Ministral 开放问答有 917 份被判给人类。见[相同分数段的反例](SCORE_SHIFT.md)和[收到一条提示能有多大把握](COUNT_ALERTS.md)。

## 文件和查阅方法

- [下载 21 页中文报告](output/pdf/Origin24-report-zh.pdf)。第 3 至 7 页逐域对照，第 8 至 12 页给出反例、依据和识别结果，第 13 至 18 页复核历史评分、句尾、微调、音乐、同题排序和中文说明，第 19 至 20 页展示格式对照和中文咨询复测。最后一页列出使用方法。
- [下载结果工作簿（15 张表）](output/Origin24-results-zh.xlsx)。在“研究概览”B29 切换领域，观察四组生成器的检出率、只改句号的影响和同题多份稿件能否全部判对，以及遮掉字词后的表现。在“逐域结论”按原表行号查两项数据、有效分母和复核方法。表头的链接可打开说明和来源。
- [打开作品对照页](explorer.html)。盲看 607 对测试文本、21 对图表和 [952 对版面线框](PAGES.md)。可逐一试删 [5,133 个文本位置](STABILITY.md#自己核查一段)，查看[同题多稿的分数与误判](MATCHED.md)或[调整镜头顺序](CINEMA.md)。
- [打开逐件复查页](evidence.html)。从 36 个领域中筛出误判、改先验、核查同题计数和隐藏一条依据后的分差。参见[复查步骤](EVIDENCE_BOARD.md)。[四声部听辨室](music/listen.html)另有 301 份历史片段和 25,173 份生成片段，也可载入自己的四轨 MIDI，详见[曲谱许可](music/README.md)。
- [取得数据和测量](DATA.md)。可直接读 [4,179 对文本和 21 对图表](data/readable/README.md)、[主研究测量表](data/)和[289 项定义](MEASUREMENTS.md)。原件受限时只提供测量和再取得方法。完整研究工作区可打开[本机材料库](LIBRARY.md)按编号核对原件。
- [重训与复算](REPRODUCE.md)。[微调集](sft/README.md)给出可公开的训练输入与监督目标。[模型卡](MODEL.md)和[历史版同题比较](ARCHIVE_FIT.md)说明如何校准和拒判。各项数据的年份与再分发限制见[来源与署名](SOURCES.md)。

## 试一份材料

请先取得完整仓库。已在本地打开本分支时可以跳过这一步。以下命令均从仓库根目录运行。

```sh
git clone --single-branch --branch work/three-stage-pipeline https://github.com/Prism-Shadow/TuringBench.git
cd TuringBench
```

### Windows

1. 有 [uv](https://docs.astral.sh/uv/) 时，首次双击 [setup.cmd](setup.cmd)。它会按锁文件在仓库的 `.venv` 中安装依赖，另下载并校验约 3.32 GB 的固定基础权重。已有相同文件时复用。脚本需要联网准备，后续分析可离线运行。
2. 双击 [start.cmd](start.cmd)，保留命令窗口。在浏览器选择“素材分析”，粘贴文字或载入文件。已知领域时建议手选。首次分析和更换材料类型时需要加载权重。查看结论、支持与相反线索，再看删段或移除测量项后的变化。文字可勾选“再用逐段模型核对”，[同时查看两种估计](AGREEMENT.md)。
3. [read-passages.cmd](read-passages.cmd) 单独打开长文模式。它按段独立估计，能复算每段对总体得分的贡献。可跟着[一篇得分 87.5% 仍证据不足的小说](PASSAGES.md)核对。若已知文字领域，还可用 `.\research\origin24\start.cmd --archive` 打开[使用早期档案重新微调的读文版](data/archive-text/README.md)。另可双击 [read-counts.cmd](read-counts.cmd) 或用 `start.cmd --counts` 启动[中文计数说明](COUNTS.md)，查看同一档位的模型和历史材料对数及隐藏主要线索后的变化。六个新增英文文类在材料类型列表末尾，需要手动选择。结束服务按 Ctrl+C。可在命令行运行 `.\research\origin24\start.cmd --cpu --no-browser`，再访问窗口打印的本机网址。

### Python

建议使用 64 位 Python 3.12 和独立虚拟环境。激活环境后运行下面的命令。仓库内已有微调增量和校准参数。基础模型保存在当前目录的 `models` 下。需要用其他缓存时见[复现指南](REPRODUCE.md)。

```sh
python -m pip install -e ".[origin,origin-model,origin-pdf]"
python -m turingbench.origin.fetch --model student dino clip
python -m turingbench.origin --serve --port 0 --open-browser
```

需要留档时，在结果的“主要线索”里打开“保存本次分析”。TXT 摘要给出主要正反线索、移除后读数或统计贡献、测试表现和限制，省去材料原文及文件名。完整 JSON 另有片段及测量明细。命令行加 `--brief` 取得同样的中文摘要。多份材料可用[批量清单](INPUTS.md#一次分析多份材料)一次载入，结果逐行保存。

程序仅监听 `127.0.0.1`。分析在本机运行，文件解码会使用临时目录。命令行的 `--json` 输出可能含有原文片段，请妥善保存。使用有权处理的可信本地文件，不要将服务转发到公网。

```sh
python -m turingbench.origin --domain personal-essay --text "把这里换成待分析的整段随笔。"
python -m turingbench.origin --engine counts --domain personal-essay --file essay.txt --brief
python -m turingbench.origin --engine passages --domain fiction --file chapter.txt --json
python -m turingbench.origin --domain photo --file sample.jpg
python -m turingbench.origin --file research/origin24/examples/error-recovery.json
```

[输入说明](INPUTS.md)含图片、PDF、分镜、视频、音频、Python 源码和八种操作记录样例。使用时把示意文件名换成自己的路径。只安装 `.[origin]` 也可以用 `--engine reference` 测试轻量统计对照，无需语言模型。

### 不下载模型的最小示例

只需从源码安装本包。这里重放跨域微调模型在留出集的实际记录。`--side ai` 只选择配对中的一份，真实标签不会提供给判别器。

```sh
python -m pip install -e .
python -m turingbench.origin --sample personal-essay --side ai --replay
python -m turingbench.origin --sample personal-essay --side ai --replay --brief
```

该例的模型来源条件估计为 **44.7%，证据不足**。移除平均分句长度后为 38.8%，移除问号次数后为 65.4%。本例来源已知为模型，说明同一篇文字中可能出现方向相反的线索。要用当前环境重新算分，安装模型依赖及 `student` 后去掉 `--replay`。

## 概率和证据能说明什么

概率取决于领域、对照组和假定的模型比例。默认两类各半，可通过 `--prior 0.1` 设为 10%。这只改变先验。**证据不足时请保留这个结论，不按 50% 强行归类。** 分数不代表机器撰写的篇幅，也无法证明作者身份、是否作弊或是否侵权。

本研究对支持推理的 Qwen3-0.6B 做 LoRA 微调。依据监督来自在训练分区内按组交叉拟合的统计模型和删项比较，模型先选正反线索，再给出来源分差。程序通过实际删段或删项检验这些依据。逐段版本另用能够直接加总的贡献。外显依据可查错，不能充当模型内部思考过程的记录。[同题、同训练预算的比较](SUPERVISION.md)没有发现先报证据编号能稳定提高排序表现。比较不同训练目标、直接读文和统计对照时，请结合[模型卡](MODEL.md)的独立评测和限制。

本研究没有组织新的真人盲评。历史读者评分、任务成功条件、词频线索和模型评审分列展示。被引用的作品、数据集与基础模型各自适用原条款，详见[来源及署名](SOURCES.md)。

## 按问题查专题

| 想核对什么 | 实验与档案 |
|---|---|
| 何时采取行动 | [接话与检索](BEHAVIOR.md) · [调整选项顺序](ORDER.md) · [四人会议](MEETINGS.md) · [文档切换](RESUME.md) · [有限步数下的试探](CHOICES.md) · [双人协作与争道](TEAMS.md) |
| 回答是否贴合语境 | [对话与协写](WRITING.md) · [双关语评价](PUNS.md) · [整段对话](FED.md) · [同一句指向谁](COREFERENCE.md) · [另批中文咨询](SERVICE.md) · [间接拒绝](INDIRECT.md) · [建议与反馈](SUPPORT.md) |
| 写作质量和事实 | [商品表格与换色](CATALOGUE.md) · [中文观影短评](MOVIE.md) · [技术文档的具体约束](TECHNICAL.md) · [中文新闻](NEWS.md) · [英文新闻导语](LEADS.md) · [新闻译文](NEWS_TRANSLATION.md) · [数字勘误](ANCHORS.md) · [中文七言续写](VERSE.md) · [独立中文散文与小说](WRITERS.md) |
| 读者能否发现变化 | [换成机器续写](BOUNDARY.md) · [真实二稿和模型润色](DRAFTS.md) · [论文连续编辑](EDITING.md) · [误报与改写](TRANSFER.md) · [历史英语作业](LEARNER.md) |
| 多媒体成果 | [视觉与剪辑](VISUAL.md) · [图表读数](CHART_READERS.md) · [PDF 版面检查](PLACEMENTS.md) · [照片转码](PHOTO_GUARD.md) · [海报读者选择](POSTER_PREF.md) · [网页点击](LINKS.md) · [眼动位置](GAZE.md) · [原声与重建声](VOICE.md) · [四声部合唱](CHORALES.md) |
| 能否按答案查错 | [资料问答与弃答](GROUNDING.md) · [算式与末答](ARITHMETIC.md) · [编程反例](PROGRAMMING.md) · [用来源分数挑错的局限](SCREENING.md) |
| 原件年代与版本 | [小说早期存档](BOOKS.md) · [逐题答复核验](QA_HISTORY.md) · [历史版本选择](PERIOD.md) |
| 一条依据有多稳 | [删一个词和另删等长文字](WORD_CHECK.md) · [线索能否跨生成器重现](CUE_TRANSFER.md) · [训练时先选依据](SUPERVISION.md) · [句号](ENDING.md) · [截断](BUDGET.md) · [测量分布距离](TYPICALITY.md) |
| 误判有哪些风险 | [格式捷径](FORM.md) · [同组反复检查](GROUP_ALERTS.md) · [选用不同模型对误报的影响](SELECTION.md) · [同档分数](SCORE_SHIFT.md) · [同题多稿](MATCHED.md) · [不同模型的共性](CONSISTENCY.md) · [已有研究](CONTEXT.md) |
