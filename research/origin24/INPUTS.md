# 如何输入一份材料

先按[首页](README.md)准备好本机环境。输入一份要分析的素材。若已知它是小说、服装文案还是翻译，建议直接指定领域。自动选域只在现有类别里比较。对话输入目标回复，写作输入目标正文，请移除题目、来源说明和系统指令。

在默认本机页面输入文字或选择 TXT、MD、RST、CSV 单个文本文件可勾选“再用逐段模型核对”。[两种读法](AGREEMENT.md)共用领域和先验，只在两边明确同意时给方向。命令行或批量清单使用 `--engine agreement`，JSON 的 `estimates.review` 和 `estimates.passages` 分别给出模型来源条件估计，顶层没有 `probability`。完整 JSON 的 `readers` 含两套依据和片段。只适用下列 12 个读文领域。

[历史版原文微调](data/archive-text/README.md)另用核实过的存档和早期商品原稿训练。可在仓库根目录运行 `.\research\origin24\start.cmd --archive`，或看下方 `--engine archive` 的单篇示例。须指定已知文字领域。分数和拒判门槛来自该版独立校准，不能混用其他版本的阈值。

[中文计数说明](EVIDENCE_BOARD.md)支持 36 个领域。Windows 双击 [read-counts.cmd](read-counts.cmd)，或在命令行指定 `--engine counts`。它只接收单件测量和其他训练组的参照计数。可逐项查看同档对数、对两边最有利的线索、[跨生成器复查](CUE_TRANSFER.md)以及拿走一批校准组后的读数。[核对原文与计数](EVIDENCE_BOARD.md#怎样把文字线索定位到原文)可以查看当前文字的计数过程和命中位置，详细 JSON 也可能包含这些片段。输入短、选错体裁和更换材料来源都可能使估计失效。

指定领域且默认复核给出方向时，可在[更换生成器的对照](SELECTION.md)中核对同类提示的正确比例、未把握的范围和分母。先验需为 1%、5%、10%、20% 或 50%。这些信息在 JSON 中名为 `selection_risk`。

默认文字复核可以展开[句尾敏感性](ENDING.md)。若末尾是普通字词或紧接字词的一个句号，程序尝试只增减一个句号，保留原稿判断，另列这次改动后分数和方向。两次读数之差拆成原文模型与校准的贡献。两种读法同时开启时，只在默认文字复核一侧执行这项检查。问号、引号、省略号等结尾不会强行改写。下载 JSON 可查 `ending_check`。

本机判读可展开[与训练材料的距离](TYPICALITY.md)，查看本件材料和两类参照各自的比较。两侧距离都排在最远的 5% 时，会提示核对选域、篇幅、句末和格式等。少于 19 个校准组时标记为样本不足。这里保留原始来源估计，距离不能作为另一份来源结论。

## 文件与命令

在仓库根目录运行。`python` 代表已安装依赖的 Python，Windows 可用 `.\.venv\Scripts\python.exe`。各行相互独立，路径换成自己的文件。最后一行直接用仓库中的格式样例。

```powershell
python -m turingbench.origin --list
python -m turingbench.origin --text "把一段完整的材料放在这里。"
python -m turingbench.origin --domain fiction --file chapter.txt --json
python -m turingbench.origin --domain technical-blog --file article.md --engine passages
python -m turingbench.origin --domain fiction --file chapter.txt --engine agreement --brief
python -m turingbench.origin --domain personal-essay --file essay.txt --engine archive --brief
python -m turingbench.origin --engine counts --domain poetry --file poem.txt --brief
python -m turingbench.origin --engine counts --domain photo --file photo.png --json
python -m turingbench.origin --file draft.py
python -m turingbench.origin --file chart.png --domain data-viz
python -m turingbench.origin --file slide-deck.pdf --domain slide-aesthetics --page 3
python -m turingbench.origin --file image.jpg --domain photo
python -m turingbench.origin --file sample.wav --domain speech
python -m turingbench.origin --file cut.mp4 --domain finished-video
python -m turingbench.origin --panels p1.png p2.png p3.png p4.png p5.png p6.png
python -m turingbench.origin --file research/origin24/examples/error-recovery.json
```

| 素材 | 输入和范围 |
|---|---|
| 文字 | 粘贴、用 `--text -` 读标准输入，或使用 UTF-8 的 .txt、.md、.rst、.csv、.json、.py 文件。最多 40,000 字符，文本文件最多 200,000 字节。CSV 按普通文字读。判断图表呈现时用截图。 |
| 写作与对话 | 小说 `fiction`、生活随笔 `personal-essay`、架构文档 `architecture`、科技博客 `technical-blog`、服饰文案 `copywriting`、中文译文 `localization`、接梗 `banter`、中文知识对话 `context-recall`、分歧 `disagreement`、情绪回应 `empathy`、英文摘要 `abstract`、开放问答 `open-qa`。 |
| [新增英文文类](GENRES.md) | `--engine counts` 下手动指定书籍梗概 `books`、英语新闻 `news`、诗歌 `poetry`、食谱做法 `recipes`、论坛帖 `reddit` 或电影评论 `reviews`。除食谱取末尾外，均截取开头 80 个匹配单元，至少 50 个以英文字母开头。请提供连续正文。食谱只用做法步骤。 |
| 长文 | `review` 和 `direct` 的原文模型只读开头约 300 个词元。`passages` 把全文分成每段至多 48 个字词的近等长片段，最多取 16 段，超过时等距抽段，包括首尾。可查看实际输入、可复算贡献与试删结果。有效单元少于 12 时逐段模式拒判。 |
| Python | `python` 静态提取独立函数或脚本特征，不执行用户代码。请去掉 Markdown 围栏。 |
| 静态图片 | .png、.jpg、.jpeg、.webp、.tif、.tiff、.bmp，每图至多 4,000 万像素。指定 `photo`、`photo-32`、`poster`、`slide-aesthetics`、`data-viz` 或 `web-ui`。微型图像只接受 32×32 原图。网页用截图，程序不访问网站。 |
| PDF | 最大 64 MiB，未加密。必须指定海报 `poster` 或幻灯片 `slide-aesthetics`，页码从 1 开始。PPT 可导出目标页面或 PDF。主判定只看该页渲染图。可解析文字框时另作[三块文字的重排检查](PLACEMENTS.md)。单列分数不参与来源判定。 |
| 语音 | .wav、.ogg、.mp3、.flac、.aif、.aiff、.opus，实际解码依赖 libsndfile。最多八声道，采样率 1,000 至 192,000 Hz，读取前 30 秒转为单声道。 |
| 分镜和成片 | `storyboard` 可按顺序提供 6 至 8 张静态分镜。视频支持 .mp4、.avi、.mov、.m4v、.webm、.gif、.mkv、.mpg、.mpeg，默认 `finished-video`，检查前 420 秒能检出的第一组 6 至 8 个镜头。单镜头影片无法测剪辑顺序。 |
| 行为与接话时机 | 粘贴事件 JSON 或选文件，格式见下表。普通聊天段落、鼠标视频或游戏截图无法直接还原完整事件。 |

浏览器每次传输总量上限 64 MiB。PDF 需 `origin-pdf`。没有视觉权重时，默认照片模式仍给出跨域数值并保留证据不足的结论。显存紧张时可用 `--device cpu`。

## 八种事件 JSON

每份文件是一条对象，数组由早到晚，指示量写 0 或 1。链接都是说明输入格式的**虚构样例**，未被计入训练或评价。编号只要在同一段内保持一致即可。不要填写网址、用户名、窗口标题、文件内容或无关个人信息。字段含义见[特征代码](../../src/turingbench/origin/actions.py)。

| 领域与格式示例 | 字段与顺序 |
|---|---|
| [浏览器探索](examples/browser-exploration.json) | `initial` 是起点到目标的最短有向链接距离。`hops` 有 1 至 12 行，每行依次为新页面到目标的距离、是否返回、是否曾见、新页面出链数、是否与目标共享类别。起点距离在 1 至 10，其他距离在 0 至 10，0 为到达。起点算已见。需要已知链接图。 |
| [桌面工作流](examples/desktop-workflow.json) | `apps` 为 6 至 300 个前台应用编号，用整数或字符串，同一个应用的编号不变。研究用连续 24 次实际切换。 |
| [操作纠错](examples/error-recovery.json) | `ops` 是第一次打错**之后**的 3 至 60 次动作，主研究用 12 次。`+` 表示当前字符和目标位置一致，`x` 表示仍不一致，`-` 表示退格。起始错误不重复写入。 |
| [交互节奏](examples/interaction-pace.json) | `ms` 是相邻按键间的非负毫秒数，`kind` 标记每个间隔结束处的按键类型。0 是字母，1 是空白或其他非字母，2 是退格。两个数组等长，8 至 256 项，主研究用 32 项。 |
| [游戏协作](examples/game-cooperation.json) | `events` 有 3 至 5,000 行。每行依次为自身动作、队友动作、行动前两人曼哈顿距离是否至多 2、按方向但未移动、按方向且位置和朝向都未变。U D L R W I 依次为上、下、左、右、等待、交互。完整保留等待。 |
| [游戏探索](examples/game-exploration.json) | `points` 有 4 至 500 行。每行为 11×11 网格的两个整数坐标，各 0 至 10。包括起点、重复选择和停留。历史任务有 21 或 41 个点。 |
| [主动说话](examples/proactive-speaking.json) | `actions` 和 `state` 一一对应，4 至 40 个机会。当前消息含问号，没有收尾信号，也没有点名其他人。 |
| [知道何时沉默](examples/restraint.json) | 字段与上一行相同。当前消息有收尾信号，或点名其他人且不含问号。请将两类机会分开。 |

### 接话记录的九列

同一窗口跟踪一位近期活跃且未被点名的候选人。`actions` 中 1 表示此人是下一条消息的发送人，显示时间为同一分钟或下一分钟。0 包含没有接话、稍后才接话和无法确认在线的情况。`state` 每行的九个非负值依次是

1. 当前消息是否带英文问号。
2. 是否含感谢、告别、表示已解决等线索。
3. 是否提到最近发言的其他成员。
4. 候选人上次发言距本轮的消息数，上一轮为 1。
5. 候选人在之前 22 条消息中的发言数。
6. 之前 22 条消息中不同发言者数。
7. 当前消息与候选人之前的消息中是否有相同的连续四个或更多英文字母构成的词。
8. 当前消息的字符数。
9. 当前消息的发送者是否出现在之前 22 条消息中。

原实验使用英文技术聊天记录，选过去 22 条里至少说过两次且最近六分钟内发过言的未点名成员，再按最近一次发言选择。候选人不能与当前发送者相同。实际词表与机会选择见[抽取逻辑](../../src/turingbench/origin/turntaking.py)。中文会话或换一个时间窗口都会改变解释。

## 如何读输出

对已知领域的直接读文、默认复核和双读法，可另看[遮掉字词的格式参照](FORM.md)。在详情中展开“遮掉具体文字，只看格式会怎样？”。JSON 的 `format_check` 提供遮盖预览、频次与对数几率分量。两个读数不可相加，主判断未使用这项对照。

中文旅游咨询有明确的失效例子。指定上下文承接时，[另一批对话](SERVICE.md)中 Qwen3.5 生成的 1,200 份回复有 826 份被默认复核判给人类。即便答案里写到了所问数值，也可能出现反向排序。不能据此给客服回复归因。

- `conclusion` 可能是疑似模型生成、更接近历史人类样本、证据不足。`flags` 列出拒判原因。**有数值且证据不足时，优先读证据不足。** 请勿按 0.5 强制二选一。
- `probability` 以当前领域、条件和 `prior` 为前提，`balanced_probability` 固定两类先验各半。给 `--prior 0.1` 表示设想相似材料中模型产物占 10%。这只调整先验，不重训模型，也不能解决生成器、题材或采样变化。数值不能当作协写占比。
- `evidence.for_model` 和 `evidence.against_model` 分开列出线索。某方向没有有力影响时可为空。跨域入口的贡献来自训练参考，另有移除后的变化。文字入口的正向片段表示拿掉它时模型分数下降。逐段入口的 `ledger` 给出权重和原分，支持重算完整结果。详见[模型卡](MODEL.md)。
- `test` 的判定比例、误报和检出都来自相应的历史测试条件。`score_band` 描述相似得分档里实际出现过哪些样本。`limits` 说明适用条件。单份预测不适合作为违规处置依据。

默认复核还会列出[文字类型与篇幅相近的训练对照](PEERS.md)。打开“篇幅校准与全文统计”可看具体分档及两侧各有多少篇命中。缺少足够参照或局部频率反向时，请保留该限制。它们不改变原文模型分数。

默认文字复核或中文计数说明中，手动指定原有 12 个文字领域后，在“相同分数段的测试样本”查看[同一批题换生成器后的结果](SCORE_SHIFT.md)。程序按先验各半的读数分档。设定不同先验后，参照表保持不变。

## 复核具体读数

文字的表格线索和原文模型附带的全文统计可以展开“核对原文与计数”。程序按规范化正文重算 67 项中实际选中的指标，并展示至多三处连同上下文的节选。原文模型依靠正文得出估计，全文统计只供对照。静态图像、演示和海报 PDF 另提供[取样范围、48 项指标的测量说明和逐格读数](EVIDENCE_BOARD.md#怎样复核图像读数)。网格没有标注可能的合成区域。行为记录可以按步号查命中位置或分母，Python 程序只读语法树并举至多三处行号，不执行输入。镜头序列给出转场变化，语音按短帧注明频率、时间或取样点。具体中间数值视所选指标而定。[289 项读数定义](MEASUREMENTS.md)说明了这些规则。说明在统计表之外计算，模型不会看到命中位置或详情。完整详情可能透露原文或版式，请谨慎分享。

在整篇复核中，还可展开“词句与同段对照”。程序从相近训练稿中筛选最多两类表达，比较另删同段等长文字、删整段和重读原稿的变化。主线索会略过重读原稿的分差达到 0.08 的项。即使通过，也只能说明模型这次对相关文字敏感。没有可比项时不显示这个栏目。[筛选条件和试验结果](WORD_CHECK.md)列出人类稿也会出现的例子数。

## 保存和复核结果

本机界面和离线示例都可以从“主要线索”展开“保存本次分析”。两个文件直接由浏览器在本地生成。

- **保存摘要 · TXT** 省去材料原句、匹配词和文件名。记录结论、假设模型占比、条件估计、主要正反线索、分数段对照和使用限制。文字特征、篇幅等测量数值仍可能敏感。分享前请复核。命令行可用 `--brief`。
- **保存详情 · JSON** 同时包含 `brief.highlights` 和 `brief.text`。还可能含判别片段、逐段贡献、试删文字和表面匹配。文件只供有权查阅材料的人使用。命令行可用 `--json`。离线示例中有 `replayed` 标记，保存文件不额外写入盲看答案。

手选原表中的领域时，页面与摘要会另列一条[人工复核建议](FINDINGS.md)。它说明可以从哪里开始查证，未参与评分。自动推荐领域时省略，避免把选错领域后的建议误用到作品上。

摘要按[公开程序](../../src/turingbench/origin/brief.py)从一次判读中选取已有的线索。跨域模型只在移除项后方向一致且通过强度检查的项目中按原分差的变化量选取。读文和逐段模型分别按已列出的删段分差或加权贡献选取。正反各至多一条。只有一个方向可报告时不编造反向证据。统计对照直接列效应。概率接近 0 或 1 时，较大的原分差也可能只让概率小幅变化。摘要不额外执行一次模型推理，详表仍保留未确认线索供复核。

## 一次分析多份材料

在仓库根目录中运行以下示例。示例清单的两段文字和一组按键只演示输入格式，不属于测试集。完成后在 `outputs` 里查看逐行结果。

```sh
mkdir outputs
python -m turingbench.origin --batch research/origin24/examples/reading.jsonl --out outputs/reading.jsonl --device cpu
```

- 参照[输入清单](examples/reading.jsonl)创建 UTF-8 的 JSONL 文件。一行一个对象，恰有 `text`、`file`、`panels` 之一。`text` 是原文字符串，换行写作 `\n`。`file` 是相对清单所在文件夹的文件名，`panels` 是按顺序给出的 6 至 8 个相对路径。仅处理自己核对过的本地文件。文件应放在清单所在目录或其子目录，路径不含 `..`。读 PDF 可在对象内另加从 1 起算的 `page`。
- 一行可附上 `domain`，未指定时采用命令行的 `--domain`，均未指定时自动建议。整批共用 `--engine` 和 `--prior`。同类输入排在一起能减少权重切换。程序按顺序独立评分，一行的材料不会进入另一行的提示。`--engine reference` 可以省去模型下载，图像、事件等仍需 `.[origin]`。
- `--out` 必须是新文件。结果按 `line`（从 1 起）对应清单，`result` 中有 `decision`、`probability`、`brief.highlights`、`brief.text` 和判定限制。默认省去文件名和文字片段。另加 `--json` 时写入完整报告，可能含有原文。输出和输入都请保存在有权限的本地位置。
- 失败行只有 `line` 与 `error`，其余行继续运行。全部成功时退出码为 0，有失败行时为 1，命令或文件打开出错时为 2。错误和“证据不足”不能合并。[反复检查同一文档](GROUP_ALERTS.md)会有多次误报机会，不能累加各段的判断，也不要只留最可疑的一段。屏幕上的条数只是一批判读的分布，不能估计文件中使用过模型的比例。

## 遇到新体裁时怎样核对

**学校作业不适合直接按分数判断是否用了模型。** [英语学习稿的外部核对](LEARNER.md)里，自动选择领域时有 37 份历史首稿被误报，其中 27 份分到开放问答。对英文自动选域和手动指定随笔的整篇复核，可以在“相同文字的测试结果”里查看作业负对照。它不改变当前稿件的读数，也不说明当前稿件来自某类作者。

文字微调的结果另列[更换生成器和资料库后的表现](TRANSFER.md)。原始测试和补充实验都按指定领域、人类与模型各半计算。选择自动建议领域或自设先验，仍须注意表中的条件。若同域曾出现反向排序，警示会同时出现在分数附近、命令行及 TXT 摘要中。例如很短的咨询回复，即使看起来更接近人类，也要查看原始记录。取证时不要把多个变体或切出的短句当成多个独立证人。

## 一件材料的分数和一批提示的正确比例

指定领域使用 `--engine counts`，先验为 1%、5%、10%、20% 或 50% 且收到明确判定时，`alert_stream` 另给测试档案中同一方向提示的[按组复核](COUNT_ALERTS.md)。网页和摘要也在限制中列出。两类都从每个来源组取同一题，两边各有一份。按假设占比折算出一批提示中理论上有多少与来源记录相符。假定各组互相独立且与新材料相似，才能解释给出的保守区间。若类别是自动选的，或重放英文文类的追加生成版本，略去这项历史对照。
