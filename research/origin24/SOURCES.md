# 作品来源、年代与使用条件

[数据卡](DATA.md)给出样本单位和分母。本页说明怎样认定一份人类对照在 **2022 年 1 月 1 日之前**已存在。生成作品、评分和后来的存档可以比它新。对照的时间依据能缩小来源不明的空间，不能排除早期自动化、机器翻译、素材库、模板和多人编辑，也不能证明当代模型没有在预训练时读过这些作品。

## 从记录追到档案

[分来源明细](results/collections.csv)将 30 个领域展开为 52 个领域与来源组合，逐行列出收录年份分布、模型、语言、各分区数量、组数、分组依据及原始链接。[来源登记表](sources/collections.csv)中的 47 条匹配规则应当对每个 `source` 恰好命中一次，`*` 表示通配符。文件数量、来源规则数、数据集数量、独立作者数不能互换使用。

| 入口 | 内容 | 查验方法 |
|---|---|---|
| [归档索引](sources/files.jsonl.gz) | 7,023 个文件或范围分块，约 205.9 GB，包括核验资料、外部对照和复现所用工具 | 逐件的文件名、原始 URL、项目号或原表位置、大小与 SHA-256，部分还含固定提交、分块范围、授权提示 |
| [模型索引](sources/models.json) | 9 个检查点的 84 个文件，约 37.7 GB | 逐项列出仓库、修订号、大小与 SHA-256 |
| [补充生成器](sources/challenge.json) | 三个量化模型与 Windows 运行库，约 20.7 GB | 按发布文件名、固定版本与校验值定位 |
| [研究代码](../../src/turingbench/origin/) | 解析、筛查、取样、分组、再生成、转换和稳定编号 | [复现指南](REPRODUCE.md)说明如何单独取件和重建 |
| [可读对照](data/readable/README.md) | 经筛选的历史段落、同题生成稿、少量图表 | 按记录里的书目编号、固定 URL 及所附声明核对 |

`retrieved` 是本次取件时间。`asof` 可能是语料库、文件版本、镜像或集合的标记。主文件逐例的 `year` 以人类对照为准，有的是保守的年代上界。`case` 和 `group` 是稳定连接键。哈希可用于比对同一输入，无法提供身份保证。部分编号、URL、作者字段或原文有意省去，重建时可用经授权取得的原件和相同的处理流程核对。不得用研究索引反查个人身份。

## 第一轮年代分层

以下分层在看过部分实验结果后追加，用于找出年代依据的缺口。方法列与[分来源明细](results/collections.csv)一致。每对只归入一种主要取证方式。一种方法内的材料仍有差异。

| 主要取证方式 | 原表 24 域 | 扩展 6 域 | 解释 |
|---|---:|---:|---|
| `dated` 记录日期 | 21,473 | 1,404 | 日志、出版、文章、对象存档或论文版本日期。网页在最初发布日期后仍可能编辑 |
| `snapshot` 历史快照 | 13,580 | 1,071 | 2022 年前的仓库提交或内容与当时的 Git 对象一致 |
| `archive` 历史语料文件 | 29,677 | 0 | 有早期语料说明和成员日期记录，见[归档核验](results/archive-dates.json)。成员时钟可以被修改 |
| `linked` 作品级比对 | 1,368 | 73,087 | 用早期原件的版式、像素、亮度或文件校验值检查后来的版本。各自的比对方式见下文 |
| `catalogue` 目录或问答库关联 | 4,166 | 7,429 | 书目日期，或早期问题编号、标题与正文核对。不能保证当时的逐字版本 |
| `corpus` 最初只凭语料说明 | 8,997 | 0 | 这两套中文语料后来找到了作者原包并逐条复核，见下一节 |

[第一版敏感性检查](results/vintage.json)暂时排除 `catalogue` 与 `corpus` 两类，仍有主研究 66,098 对。只重评测试分区，未重训或重校准。文案和扩展域问答没有剩余测试对。接梗、分歧、情绪回应和小说的剩余样本所用语言和体裁也不同，差值同时包含这些分布变化。时间戳和版本链接提供的是可追查线索，这项检查没有给所有样本判一个统一的可信等级。

## 后续追溯得到的证据

[旧网址补查](EARLY_LINKS.md)另有 `early-links` 的 70 份早期网页，其中 [Common Crawl](https://commoncrawl.org/) 的 WARC 有 37 份，[Internet Archive](https://web.archive.org/) 的历史页面有 33 份。只发布出处、校验值和匿名匹配标记，用于扩大可验证历史片段范围。原文的权利仍由原持有人保留。

[逐对年代核验](PERIOD.md)在最初的年代分层上继续核对档案。可按版本和时间筛出 160,866 对，覆盖所有 30 域。这个页面上的 `archive` 筛选策略和下文第一轮的同名证据级别口径不同。前者按不同类型的作品设条件，后者只标记档案类型。可按题号查出两项依据。归档索引中 `period` 包含 5 份旧文件或校验记录与 4 份维基版本。`page-history` 包含 202 份 Common Crawl WARC 和 151 份独立的 Wayback 副本，来源有重合。抓取只取已登记的日期和地址，不能用当代页面顶替历史版本。

**中文短对话与商品文案。** [LCCC 的 2020 年论文](https://arxiv.org/abs/2008.03946)和[原作者项目](https://github.com/thu-coai/CDial-GPT)帮助定位原件。作者压缩包的训练文件日期为 2020-09-13，6,820,506 组消息与后来的镜像按顺序逐条完全一致。选入的 5,399 条还原上下文和回答后相符。另按 [Shao 等人 2019 年的文案研究](https://aclanthology.org/D19-1321/)和[2020 年的发布页面](https://github.com/ZhihongShao/Planning-based-Hierarchical-Variational-Model/tree/f100be86e41f111a15eeba13159877c55b5ae320)找到三种原始处理阶段。3,598 条文案均能对应，训练版人为引入未知词和品牌标记，需对照原稿评估。[匹配方法](COPY_PLAN.md)及[复核计数](results/zh-provenance.json)显示 8,997 对有了额外档案证据。若将它们列入 `archive`，这类在主研究中变为 38,674 对，保留目录关联以外的主样本为 75,095 对。此为补查后的数量，第一版分层仍可复现。

**古腾堡书目小说。** [对照 485 本 PG-19 与 38 本 GITenberg 旧版](BOOKS.md)，英文全书统一换行后相同，中文全书仍有差异。按原清理规则和繁简转换去除空白后，4,166 个入选上文和人类续写全部能在 2018 或 2019 年存档连续找到。加上前段 8,997 对，第一轮原表 24 域内的两组间接证据都有了逐件比对记录。其他来源仍各按原方法取证。

**技术、文学及对话。** 技术写作采用 2021 年及更早的 PEP、Rust RFC、Swift Evolution、Go、Rust、OI Wiki 等代码库快照和有独立日期的中文工程文章。小说与随笔还用到 [PG-19](https://github.com/google-deepmind/pg19)、[古腾堡书目](sources/book-catalog.json)、[中国作家网](https://www.chinawriter.com.cn/)、[历史博客语料](https://huggingface.co/datasets/barilan/blog_authorship_corpus)及本仓库既有历史参考。[原参考目录](../../02_questions/writing/personal-essay/public/)贡献 38 对、一个作者组，均在开发分区。先验题目、现代仿写和当前审批决定均未当作历史作品。英译中取 [WMT 2018 至 2020 测试存档](https://www.statmt.org/wmt20/translation-task.html)。[EmpatheticDialogues](https://aclanthology.org/P19-1534/)、[DailyDialog](https://aclanthology.org/I17-1099/)、[KdConv](https://github.com/thu-coai/KdConv)、[MELD](https://github.com/declare-lab/MELD) 与 [MUStARD](https://github.com/soujanyaporia/MUStARD)含情境扮演、情景喜剧、讽刺等不同任务。语境筛选规则无法充当人类对共情、冒犯或幽默的评分。

**开放问答和论文。** [HC3](https://arxiv.org/abs/2301.07597)来自 2022 年后。只取人类回答能与早期语料的正文及标题对应的样本。英文还核对 [ELI5](https://aclanthology.org/P19-1346/)原始问题编号清单，中文对照[百科问答与 Webtext2019](https://github.com/brightmart/nlp_chinese_corpus)。[匹配代码](../../src/turingbench/origin/qa.py)允许规范空白、标点和大小写，同题不能证明相同作者。逐条[追查旧档案](QA_HISTORY.md)后，7,396 份有同题完整回答的补充证明，另 33 份保留原级别证据。论文的模型稿取 [RAID 公开训练数据](https://aclanthology.org/2024.acl-long.674/)，用 [arXiv 元数据镜像](https://huggingface.co/datasets/ppxscal/arxiv-metadata-oai-snapshot)的历史版本原摘要作为人类侧，要求题名匹配且最近一次版本在 2022 年之前。1,404 篇中 1,399 篇与 RAID 的人类底稿经字母数字规范化后相同，另外 5 篇都在训练分区。191 个测试稿全部匹配。见[论文编号与检查结果](sources/abstracts.jsonl.gz)、[独立核验](results/abstract-history.json)。[RAID-Plus](https://huggingface.co/datasets/markstanl/RAID-Plus)及其他保留的生成器另作迁移检查。


**行动记录。** [Wikispeedia](https://snap.stanford.edu/data/wikispeedia.html) 使用点击时间。[ManicTime](https://github.com/chenjun082/manictime/tree/028a0f10b436c48bf64b0b7147d8bbb4083a5b00)、[Aalto 抄写实验](https://userinterfaces.aalto.fi/136Mkeystrokes/)、[二维网格实验](https://github.com/charleywu/gridsearch/tree/00101202f448150f2a194b75908e6e2604475d4b) 和 [Ubuntu IRC](https://github.com/jkkummerfeld/irc-disentanglement/tree/35f0a40eb0abc24ae0116bb9f570d11492880b4d) 各有不同形式的任务或采集记录。IRC 以同日接话机会分组，不能重建每个参与者的在线状态。协作游戏的下载提交时间为 2022 年。对照[原项目 2019-08-07 的提交](https://github.com/HumanCompatibleAI/human_aware_rl/tree/712adf84d696233fc1ccbab34b797a5bacdd3ebd/human_aware_rl/data/human/anonymized)，人机文件的 Git 对象哈希完全相同，双真人文件的 SHA-256 和长度还原出相同的 Git LFS 指针。取证步骤见[档案检查程序](../../src/turingbench/origin/vintage.py)。另将 2019 年双人类的 200 个席位与整理版逐项核对，并把项目标为 2020 年、在 2022 年 11 月提交的[双人类记录](TEAMS.md)另作外部负对照。未让智能体操作真实账号、网站或个人电脑。

**图形、版式和剪辑。** [Crello 2021 年首发说明](https://github.com/CyberAgentAILab/canvas-vae/blob/59c03b03cf48d3440b1407952ace05a3eda159f2/docs/crello-dataset.md)与[新版镜像](https://huggingface.co/datasets/cyberagent/crello/tree/7997e2f434ee4aa73cf4cdf22c5954cb175872e1)经模板编号、画布、文字层数和文字框坐标核对。全部 942 张海报与 426 页幻灯片能匹配到 2021 年首版，坐标归一化误差均在千分之一内。颜色、内容、字体及光栅化过程仍可能不同。详见[核验办法](TEMPLATE_PLAN.md)与[实测](results/template-history.json)。网页使用 [CSS Zen Garden 的历史版本](https://github.com/csszengarden/csszengarden.com/tree/b064606eb927bb5907e4fe41d641d61769a04b80)。数据图表来自公开的 FIT3179 作业快照和 [Vega-Lite 示例](https://github.com/vega/vega-lite/tree/97ea19e9bbae3179cd501f8776bda75b18758adf/examples/specs)。作业索引只给项目号及固定版本。分镜和影片选自 [Internet Archive](https://archive.org/details/movies)、[Prelinger Archives](https://archive.org/details/prelinger) 及 [Ducks 的分镜版本](https://github.com/wonderunit/ducks-storyboarder/tree/2fcf2305061c82edeb1e7cb92fe99c6240827f75)，采用归档时间与相应文件的修改时间上界。只公开顺序、测量值与部分媒体索引，作品权利依各自条目。

**照片。** 普通照片使用[混合生成图像档案](https://huggingface.co/datasets/Shanmuk4622/ai-detection-dataset-v2)中的 COCO 子集。根据数据卡，作者以生成式图像描述作为多个系统共享的提示。研究直接核对编号、提示一致性和历史原件。5,000 张人类侧材料都能从 [COCO train2017](https://cocodataset.org/#download) 经方向校正、居中裁方、Lanczos 缩放与 JPEG 质量 95、4:4:4 处理后逐像素重现。每例的人类侧 `audit.verified` 都是 `exact_rgb`。相同内容条件仍允许构图完全不同。在生成系统、压缩史、尺寸和材料选取上均有局限。未使用 ImageNet 侧样本。

**微型图像。** [Bird 与 Lotfi 的 CIFAKE](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images)的模型侧来自 Stable Diffusion 1.4。人类侧与 [CIFAR-10 官方二进制包](https://www.cs.toronto.edu/~kriz/cifar.html) 比对。对 58,653 个入组对照，按相同 JPEG 参数重新编码后有 8,797 个解码 RGB 完全相同，58,627 个在平均通道绝对差不超过 5 时有唯一对应。其余 26 个的[独立最近邻诊断](results/cifar-unresolved.json)保留。事后补充的[亮度平面检验](LUMA_PLAN.md)直接比对灰度解码字节。全体 60,000 张人类图一一匹配到相同分区，60,000 张合成图无匹配，原来 26 张也均定位到同一原图。[定位表](sources/cifar-luma.jsonl.gz)和[结果](results/cifar-luma.json)与[最初的彩色检验](results/cifar-anchors.json)分开保留。该检验不声称彩色通道相同。主分析按来源类别等量取样，不要求画面一一对应。

**语音及代码。** [ASVspoof 2019 LA](https://doi.org/10.7488/ds/2555)从官方压缩目录与三个协议核对标签、文件长度和 FLAC 成员 CRC。镜像和协议以清单版本为准。CRC 检查一般传输差错，不能证明作者。主实验按说话人和近似时长配对。[LibriSeVoc](https://doi.org/10.5281/zenodo.15127251) 独立实验在全部 13,201 个编号上确认了人类文件与 [LibriTTS 2019](https://www.openslr.org/60/) 逐字节相同，再对照六种声码器重建。[语音复核](VOICE.md)给出逐句核验与转码比较。Python 参考实现来自 [MBPP](https://github.com/google-research/google-research/tree/cac4a7f3b82ab629e25fa8afe33ce80cc6933e54/mbpp) 与 [HumanEval](https://github.com/openai/human-eval/tree/312c5e5532f0e0470bf47f77a6243e02a61da530) 的 2021 年快照。按题目隔离。已公开题目和测试都可能在预训练中出现。

**景别与切镜时间。** [CineScale v1](https://doi.org/10.17632/th46h4vdwd.1)，Mattia Savardi、András Bálint Kovács、Alberto Signoroni、Sergio Benini，2021 年 3 月 2 日，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。将每秒标签合并为等景别段，按八段生成研究用序列。另一批镜头时间表由 James E. Cutting 团队整理，取自 Jimmy Melican 的 [MovieShots 2020 年提交](https://github.com/jmelican21/MovieShots-Package/commit/258a62d6663407b2447028ce24bbc5c7f0b55d4f)中的原始工作簿。项目有[软件许可](https://github.com/jmelican21/MovieShots-Package/blob/258a62d6663407b2447028ce24bbc5c7f0b55d4f/LICENSE.md)。自行核对帧差和秒数，只公开分档结果，未复制程序、工作簿或时间码。详见[剪辑实验](CINEMA.md)。

## 独立评价与迁移材料

以下材料和上述多个测量版本均不加回 162,252 对。评分年代、生成器版本与历史人类作品的入选年代须分别解释。

[中文文学补测](WRITERS.md)单独取自中国作家网的[散文](https://www.chinawriter.com.cn/404015/404018/)与[小说](https://www.chinawriter.com.cn/404015/404017/)栏目。归档索引中 `writers` 有 979 份 [Common Crawl](https://www.commoncrawl.org/url-index) 范围分块和 62 份 [Wayback](https://github.com/internetarchive/wayback/blob/master/wayback-cdx-server/README.md) 历史页面。正文仅本地研究使用，不随仓库分发。保留网页定位信息以供核验，不提供作者名单。

| 资料与用途 | 边界及实验记录 |
|---|---|
| [RoFT 论文](https://ojs.aaai.org/index.php/AAAI/article/view/26501)、[数据与选项定义](https://github.com/liamdugan/human-detection/tree/d5123a72beb9020957c3319a0da46e4eb43014e4/data) | [读者逐句判断](BOUNDARY.md)使用 2021 年 8 至 12 月提交的判断。早于 2022 年的是展示和答题时间，档案稍后公开。只发数字、固定选项汇总和分组测量，不含原文、自由回答或读者标识 |
| [FED 2020 论文](https://aclanthology.org/2020.sigdial-1.28/)和[作者存档](https://github.com/Shikib/shikib.github.io/blob/544278449b5ac8640a24c5c79d0bcf20b2052f9d/fed_data.json) | [125 段历史对话评分](FED.md)。只发布分档计数与组别，记录论文与文件分母差异 |
| [WMT 2021 英译中](https://github.com/wmt-conference/wmt21-news-systems/tree/20c714ea2588a6717e99a347a2c1310c0e12b421/xml)和[原始评分](https://github.com/wmt-conference/wmt21-news-systems/tree/f41750dadbf2ba6ab01ca5380347d253298a3427/humaneval/newstest2021-EX_and_XY) | 2021 年新闻档 68 篇、1,002 题、两份参考与 29 套系统，评分表及说明为后续发布。只发[衍生测量](data/news-translation/)和结果。评者编号和译文不公开 |
| [HANNA 故事评分](https://github.com/dig-team/hanna-benchmark-asg)、[WMT 专家错误标注](https://github.com/google/wmt-mqm-human-evaluation)、[USR 对话评价](https://shikib.com/usr) | 历史人工评分，固定系统与读者。见[评分方法](SUPPLEMENTS.md)和[对话方法](VALIDATION_PLAN.md) |
| [Otani 等的图像评价](https://github.com/mayu-ot/tti-human-eval)、[COCO 验证照片](https://cocodataset.org/#download) | 评分是图文对应和真实感。见[照片方案](PHOTO_PLAN.md)与[复核方案](PHOTO_GUARD.md) |
| [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)、[BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)、[Synthbuster](https://zenodo.org/records/10066460) | 前两组只测人类侧，后一组只测模型侧。不得拼成同题对照 |
| [CLIC 2020](https://www.tensorflow.org/datasets/catalog/clic)、[Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html) | [外部照片误报检查](LENS_PLAN.md)，按原片或花卉类别分组。CLIC 图像成员时间为 2017 和 2020 年，花卉论文发表于 2008 年，压缩包中图片时间为 2009 年，索引取 2009 年。照片只在本地解码 |
| [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)、[MBPP+ v0.2.0](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0) | [EvalPlus](https://github.com/evalplus/evalplus) 的普通版和 OriginFmt 提供追加输入与预期值，参见[代码核验](PROGRAMMING.md)。保留原始 2021 年参考程序作历史侧 |
| [Juffs、Han、Naismith 于 2020 年发布的 PELIC](https://doi.org/10.5281/zenodo.3991977) | [英文学习稿的外部误报检查](LEARNER_PLAN.md)，按[2021 年档案](https://github.com/ELI-Data-Mining-Group/PELIC-dataset/tree/b62f0830466543bb465e849c09c81f4e3ecc149e)核对。[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。只做非商业统计研究。不含原文、改稿、个人记录或单篇分数 |
| [He、Peng 和 Liang 的双关语评测](https://github.com/hhexiy/pungen/tree/db733d26a366caa8df0eb14b09f509ca446ec32b) | [听出双关和觉得好笑](PUNS.md)。2019 年问卷里的人工句子再对照 2017 年资料。只发题内去标识数值，不含原句、读者编号或评论 |
| [基础图表读者实验](https://github.com/gtvalab/ChartsEffectiveness/tree/3567c5c54c8e3347143cb1660b0ac6da9e4d3a6d)与[点图编码实验](https://github.com/uwdata/visual-encoding-effectiveness-data/tree/a1441f367fb38052c75d4c5a5dde26bb41fd99f0) | [按任务推荐的方案](CHART_READERS_PLAN.md)，两项原始资料均见于 2018 年。点图用 2019 年快照，回答文件在[2018 年提交](https://github.com/uwdata/visual-encoding-effectiveness-data/commit/4a1162547ff39ca0455d5bdb0e23bf9f3afef632)中已存在。仅给分组测量值和选择分数，无读者编号、设备、人口资料或原题 |
| [ACL Anthology 历史目录](https://github.com/acl-org/acl-anthology/tree/072440a085d6f80b402585f1fa9f6f2b9f980d80/data/xml)及历史课件 | [PDF 版面方案](CONFERENCE_PLAN.md)另核对发布时目录中的 CRC。课件另取 [DS-UA 111](https://github.com/jpowerj/dsua111-sections/tree/7a6081b9d99eaa24190e2b8c1c774ed4d9918acd)与 [Power BI 演示](https://github.com/marclelijveld/Slide-decks/tree/2e95c65cbdec7a5a224c3165692392b1624223b2) |
| [KaVE](https://www.kave.cc/datasets) | 编辑后保存事件与[跨文档切换](RESUME.md)，限科学研究。只公开[保存](results/save-behavior.json)、[文件去向](results/document-returns.json)和[是否切换](results/document-switch.json)的汇总，不公布人员和编码活动 |
| [CoAuthor](https://coauthor.stanford.edu/) 和 [OpAI-Bench](https://huggingface.co/datasets/OpAI-Bench1/OpAI-Bench) | [协作记录重放](COAUTH_PLAN.md)与[人类底稿的局部改写](EDITING.md)，混合稿无二元作者真值 |
| [Joshua Maynez、Shashi Narayan、Bernd Bohnet、Ryan McDonald，2020](https://aclanthology.org/2020.acl-main.173/) 的 [XSum 标注](https://github.com/google-research-datasets/xsum_hallucination_annotations/tree/4abdbb2c807cb93c1df1188a1992d20a55cdcc34)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [新闻导语核查](LEADS.md)。核对 [XSum 新闻集](https://aclanthology.org/D18-1206/)，把标注区间变为匿名投票计数，另算词语复用和检测结果。保留本条署名与变更说明。未附新闻或摘要文本 |
| [C-ReD](https://github.com/HeraldofLight/C-ReD)、[THUCNews](https://github.com/thunlp/THUCTC)、[英语写作偏差研究](https://arxiv.org/abs/2304.02819) | [不同题材基础率与误报](NEWS.md)，原文筛选和英语背景均有局限，不将外部英语稿计入历史主集 |
| R. Stuart Geiger (2020), [ArXiV Archive](https://doi.org/10.5281/zenodo.1463242) [固定版本](https://github.com/staeiou/arxiv_archive/tree/f043eb1d71da6ed2fb9eac63ab8707359ff606ea/processed_data) | [历史两次投稿](DRAFTS.md)（[方案](DRAFTS_PLAN.md)），按论文编号和版本时间与较新元数据交叉核验。保留 1,915 份有改动的摘要及 256 份正文相同的版本对照，原稿留在本机 |
| [CrossWOZ](https://aclanthology.org/2020.tacl-1.19/)、[动手学深度学习](https://github.com/d2l-ai/d2l-zh)、[WritingPrompts](https://aclanthology.org/P18-1082/) | [不同来源的文字检验](TEXT_TRANSFER_PLAN.md)。包含受控的资料卡数字替换。另从 [CrossWOZ 的 2021 年固定版本](https://github.com/thu-coai/CrossWOZ/tree/265e97379b34221f5949beb46f3eec0e2dc943c4/data/crosswoz) 取 `train.json.zip` 的 5,012 段历史对话，按[复查方案](SERVICE_PLAN.md)抽取 1,200 段，仅做外部评测 |
| [CMRC 2018](https://aclanthology.org/D19-1600/) 和 [SQuAD 2.0](https://aclanthology.org/P18-2124/) | [短答案和证据移除](GROUNDING_PLAN.md)，逐字相同的答案仅凭材料无法区分 |

## 署名、保存与使用

请随复制的材料保留来源、版本、署名、变更及适用条款。能够从公共地址取得文件不代表可以重发原件或将其用于任何目的。清单里未填授权字段表示没有在此处记录，不能视为公版。各研究资料、文字摘录、图片、标注、模型和工具分别遵循原权利人的条件。本仓库没有给这些第三方作品授予统一许可。

* [可读子集](data/readable/README.md)含单独的署名和声明，文字生成的部分不归给历史作者。模型增量的基座和版本参见[模型卡](MODEL.md)。请勿把模型续写误引为原作。
* © 2023 Quentin Bammey，[Synthbuster](https://zenodo.org/records/10066460) 采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。提取的是匿名图像测量和测试分数。涉及该数据的衍生材料沿用此条件。[LibriSeVoc](https://doi.org/10.5281/zenodo.15127251) 与 [LibriTTS](https://www.openslr.org/60/) 按各自记录处理，提取的是片段测量和匿名比较，不公开音频或可听的重建材料。
* 访谈、聊天、考试作文、声音、键盘事件、具体媒体帧、真实活动记录、用户信息及完整私人工作目录不随仓库分发。按个人、日期、组或题目汇总的结果不得作为个人评价、身份查找或惩处依据。模型增量也有记忆训练材料的风险。研究接口只做受限证据和标签预测。
* 复现者应按所在地区、用途和原站条件自行判断能否使用原件。数据集可能发生撤回、内容更新、授权变化或链接失效。获取器遇到不一致应保留错误，不静默替换。若需查找某条记录或更正授权，提供领域、`case` 或原始项目号即可，不要在公开问题中贴私人原文。

**间接回答。** [Annie Louis、Dan Roth 与 Filip Radlinski，Google LLC，Circa 2020 年 10 月版本](https://github.com/google-research-datasets/circa/tree/eaeeea4bcfbe38d1a66aa4028b31e06a8c366c7f)，[论文](https://aclanthology.org/2020.emnlp-main.601/)。[项目说明](https://github.com/google-research-datasets/circa#license)的署名协议文字与所链协议不完全一致。保留作者和来源，对改编的[投票计数](data/indirect/votes.jsonl.gz)沿用其链接的 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。提取每题一条回答的五类计数，合并部分选项并重编题号。未再分发问题、回答或原始标注顺序。

**情绪回应策略与反馈。** [Liu 等，ACL 2021](https://aclanthology.org/2021.acl-long.269/)，[清华大学 CoAI 组 ESConv 公开项目](https://github.com/thu-coai/Emotional-Support-Conversation)，按项目说明仅供学术研究。取[2021 年 12 月 13 日的原件](https://github.com/thu-coai/Emotional-Support-Conversation/tree/6719accba17227fbb5a26191a5d6ed1ab6b7caca/codes_zcj/_reformat)，Git 对象 `2f7a69eeda505053eac68f9ab26fd728d0f6db31`。只提供[汇总对照和研究方法](SUPPORT.md)，不发布对话、单人问卷和逐条回应。

## 另六类英文写作材料

[附加研究](GENRES.md)使用 [Dugan 等，ACL 2024](https://aclanthology.org/2024.acl-long.674/) 的 [RAID 公开训练集](https://huggingface.co/datasets/liamdugan/raid/tree/865cac74188466cb0c3b7574a10204007b57a459)。保留原始、未施加额外处理的版本。仅在本机核对剧透、评论、新闻等材料，不共享作者、正文、题名、可还原的词元、嵌入或原始编号。对[项目来源说明](https://github.com/liamdugan/raid/blob/411875b8b20fc4c52fea964912d5cf295e44ef28/generation/sources/README.md)和论文所说的历史库，逐一记录能实际对应的版本。下面列出的独立核对库不必然是原作者生成时使用的副本。原文及各档案依原有条件使用。

- **书籍梗概。** [David Bamman 和 Noah A. Smith 的 CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html)收录维基百科梗概，附[署名相同方式共享协议](https://creativecommons.org/licenses/by-sa/3.0/us/)。按书名和梗概正文核对 2013 年的压缩包。梗概可能由多名编辑共同完成，原著作者不能替代编辑者身份。
- **新闻。** [Derek Greene 和 Pádraig Cunningham 的 BBC 档案](https://derekgreene.com/bbc/)列出 2004 至 2005 年报道，原文属 BBC，仅作非商业研究对照。压缩文件有后来更新的成员。另按[2019 年 12 月 12 日的快照](https://github.com/mdsohaib/BBC-News-Classification/blob/ba56609fe89a8e9390bf7d2ea6966c4f27dfb8fe/bbc-text.csv)比对题名和正文，覆盖全部入组记录。
- **诗歌。** [Michael Arman 的 Poems Dataset](https://www.kaggle.com/datasets/michaelarman/poemsdataset)收录于 2020 年。以文件日期和正文作为依据，诗人由档案文件名的字段近似表示。数据卡标签不足以推断原作者作品的再利用条件。
- **做法说明。** [Bień 等，INLG 2020](https://aclanthology.org/2020.inlg-1.4/)是 RAID 所列的食谱来源。另以 [Food.com Recipes and Reviews 2020 年快照](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews)取 `recipes.parquet` 做独立核对，筛查发布日期和压缩包成员时间。入选步骤来自这个更早的档案，只取题名和有序步骤共同匹配的子集。没有把配料表计入已验证步骤。
- **论坛帖。** [Sentence Transformers Reddit 标题和正文](https://huggingface.co/datasets/sentence-transformers/reddit-title-body/tree/60f9fef73b56b73dfaefeab3729410f3cf9f846d)的 2021 年分片。Gzip 头日期为 2021 年 9 月 21 日 UTC。按标题、正文同时核对，多个板块有完全相同记录时排除。年份是文件层证据，没有把所有帖子归为当年某一天。
- **影评。** 项目说明指向 [Pal 等的 2020 年数据集](https://doi.org/10.21227/zm1y-b270)。实际核对使用 [Maas 等的 2011 年档案](https://ai.stanford.edu/~amaas/data/sentiment/index.html)、[Rishabh Misra 的 IMDb Spoiler Dataset](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）和 [IMDb Review Dataset，2021 年 1 月](https://www.kaggle.com/datasets/ebiswas/imdb-review-dataset)。后二者同时检查评论日期和档案年份，2021 年库只读六个正式分块，不重复加入示范子集。统一换行标签及转义后比较正文，未用评论者资料。年代核对不证明原始作者身份。

## 技术续写所用的原件

[同文参照与案例](TECHNICAL.md)使用原有资料的同一留出分区。固定版本为 [Python PEP](https://github.com/python/peps/tree/f2f542d54442d7304b95ff6652ec89b6e6a2d45b)、[Swift Evolution](https://github.com/swiftlang/swift-evolution/tree/23405a18e3ebbe69fcb37b0d316aa4ec5a7b6c46)、[Rust RFC](https://github.com/rust-lang/rfcs/tree/16f3bc024bdef9db7502ffbefeb602c37cee20bf)、[OI Wiki](https://github.com/OI-wiki/OI-wiki/tree/777cee43cb0eba12092a7af061b6157b0d66a113)、[Go Blog](https://github.com/golang/website/tree/f07bd53eacd2d2fce298fb0ea31be6c21f477159)、[Rust Blog](https://github.com/rust-lang/blog.rust-lang.org/tree/9c13875bb1aded2812d9acaf5351238c1a2a08e4)和能[逐项核对到旧网页](PERIOD.md)的美团技术文章。PEP 编号查找包含 .txt 和 .rst 版本，新增续写比较本身只用 .txt 文件对应的原题。公开材料以数字统计为主，正文授权见[可读片段说明](data/readable/README.md)。

### 设计读者的逐题选择

[O'Donovan、Agarwala、Hertzmann，2014](https://www.dgp.toronto.edu/~donovan/layout/)的[论文](https://www.dgp.toronto.edu/~donovan/layout/designLayout.pdf)、[附录](https://www.dgp.toronto.edu/~donovan/layout/appendix.pdf)及补充页面作为年代和实验条件的依据。使用其[职业设计师比较](https://www.dgp.toronto.edu/~donovan/layout/retargetDesignerResults/index.html)和三套改稿比较，分别为[抽取集](https://www.dgp.toronto.edu/~donovan/layout/improvementResultsAll/index.html)、[前二](https://www.dgp.toronto.edu/~donovan/layout/improvementResultsBest/index.html)、[末二](https://www.dgp.toronto.edu/~donovan/layout/improvementResultsWorst/index.html)。[转换任务训练清单](https://www.dgp.toronto.edu/~donovan/layout/retargetTrainingData/index.html)和[改稿训练清单](https://www.dgp.toronto.edu/~donovan/layout/improvementTrainingData/index.html)按公开题名核对。图片版权归原权利人，原图和参与者标识不随仓库发布。存档索引按结果页、题号及侧记录原图散列，下载器在本地从已校验的结果页解析链接。详见[读者对照](POSTER_PREF.md)。

## 中文观影短评

[Qing 等，ACL Findings 2026](https://aclanthology.org/2026.findings-acl.2119/)发布的[十份中文影评表](https://github.com/HeraldofLight/C-ReD/tree/b90072cd218b6ebdbd1d1478ce6e439677f18192/benchmark%20data/film%20review)提供人稿、提示与九组生成稿，使用与新闻材料相同的固定提交。另据 [ChineseNlpCorpus 的 DMSC 登记](https://github.com/SophonPlus/ChineseNlpCorpus/blob/master/README.md)追溯至 [utmhikari 的 Douban Movie Short Comments 第 7 版](https://www.kaggle.com/datasets/utmhikari/doubanmovieshortcomments)。[版本元数据](https://www.kaggle.com/api/v1/datasets/view/utmhikari/doubanmovieshortcomments)中第 7 版日期为 2017-03-06。当前下载容器的 CSV 成员时间为 2019-09-20。另按正文中的采集日期和评论日期复核，不用容器时间替代发表时间。[选择记录](data/movie-opinions/selection.json)与[正文测量](data/movie-opinions/)可查来源计数。原评论、用户名、题目原文、单条原始 ID 和可读模型稿不随本研究发布。档案中一个账户的字段不能用于确定真人身份。

## 网页阅读的注视位置

[FiWI 项目主页](https://www-users.cse.umn.edu/~qzhao/webpage_saliency.html)提供作者存档，配套论文为 Shen 与 Zhao 的 [Webpage Saliency，ECCV 2014](https://www-users.cse.umn.edu/~qzhao/publications/pdf/webpage_eccv14.pdf)。索引中 `webpage-gaze` 对应原件 `webpage_dataset.zip`，SHA-256 为 `e2931b93eaa6858a6fbbe5383e6e86ed2169097f628d793b2ccb39570a7f6bc2`。作者以图片、文字、混合三类组织 149 张屏幕图。截图的档案内部时间为 2013 年，整理的注视记录为 2014 年。时间判断以论文和随附文件共同支持，不能推出每一处素材的创作者身份。

[分析](GAZE.md)从 `fixations.mat` 按文件名逐页匹配，另查两套截图副本的 CRC。实验屏幕为 1360 × 768。截图中 61 张为 1366 × 768，1 张为 1200 × 750 且报告为 JPEG 编码，扩展名与其余图片相同。主分析按整图缩放，另报尺寸相符的 87 张。未运行包中脚本。没有将网页原图、单人轨迹、记录文件名或身份资料列入发布。随附说明未见原始图像的统一开放许可，请依原项目条件使用。

## 四声部合唱曲

[音乐曲目、快照与授权](music/README.md)逐档列出变化。历史来源是 Craig Stuart Sapp 数字本的[2021 年固定快照](https://github.com/craigsapp/bach-370-chorales/tree/a7bbe606798babc370983eed6cb094852042bbba)，适用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。模型对照为 Omar Peracha 的 [JS Fake Chorales](https://arxiv.org/abs/2107.10388) 和 Wu 等的 [CocoChorales](https://magenta.tensorflow.org/datasets/cocochorales)，适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。保留曲谱片段、票数汇总和谱面测量，统一播放音色，没有使用原始录音。专题独立发布，未放进语言模型的训练集。

## 探索与反应时

[Gershman，Cognition 2018](https://gershmanlab.com/pubs/Gershman18.pdf)与[原作者的分析仓库](https://github.com/sjgershm/exploration/tree/fcdc026528228db61c85e59e2c9fb865db08c699)提供游戏规则和记录的年代依据。使用 2019 年 5 月存档中的 `data1.csv` 和 `data2.csv`。散列值见[读取程序](../../src/turingbench/origin/choice_tasks.py)和[文件索引](sources/files.jsonl.gz)的 `choices` 项。文件分组与文中人数、分数波动与文中参数存在差异，处理见[实验记录](CHOICES.md)。本研究发布分组统计，原文件和逐人逐局动作不转发，也不将两份文件中的编号跨表匹配。

### 指代与成对语境

- [Jun Quan 等，RiSAWOZ，EMNLP 2020](https://aclanthology.org/2020.emnlp-main.67/)。依[作者对数据的单独说明](https://github.com/terryqj0107/RiSAWOZ/blob/8b486962531f8968ee4f0db21b7f089418e85aec/README.md#data-license)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。重排原始推荐、指代链和人工补全，取数值标签并重新编组，未分发对话或补全文字。
- [Scott Martin、Shivani Poddar、Kartikeya Upasani，MuDoCo，LREC 2020](https://aclanthology.org/2020.lrec-1.13/)。[Facebook Research 2021 年 8 月快照与授权](https://github.com/facebookresearch/mudoco/blob/9f233796d8a4668c81399c214ec02221fca090e5/LICENSE.md)，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。仅作非商业对照。两类对话都选取片段，提取并重编码指代位置、二元选择及计数，删除原始姓名、编号和台词。[中英文对照](COREFERENCE.md)中 `language=en` 的对话及相应衍生材料沿用非商业署名条件。
- [Timothée Bernard 和 Ting Han，Mandarinograd，LREC 2020](https://aclanthology.org/2020.lrec-1.3/)。用[2019 年版本](https://gitlab.com/vanTot/mandarinograd/-/tree/1d902a32004c9215d729bf9e06526c4506530ed0)公开的 XML 与原始标注核对选择项，未见单列的数据再分发许可。仅计算汇总和匿名二元选择，无原题文字。
- [Keisuke Sakaguchi、Ronan Le Bras、Chandra Bhagavatula 和 Yejin Choi，WinoGrande，AAAI 2020](https://cdn.aaai.org/ojs/6399/6399-13-9624-1-10-20200517.pdf)。[数据条款 CC BY](https://github.com/allenai/winogrande#license)。1.1 版 SHA-256 与 [2020 年登记的摘要](https://github.com/huggingface/datasets/blob/3699d78a19102c1fbe6a6d3d6d4a936e4e0793ec/datasets/winogrande/dataset_infos.json)相同。重新配组、去重、交换候选编码，只留数字标签与评分。

## 可验算的应用题

[SVAMP 的 2021 年提交](https://github.com/arkilpatel/SVAMP/tree/7827fb803c3f6b017086f75024515b15bf31900f)与 [GSM8K 的 2021 年提交](https://github.com/openai/grade-school-math/tree/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc)留有当时的问题与解答、方程标注。冻结了两份原件及各自 MIT 许可，见[验算说明、档案键和原作者](ARITHMETIC.md)。原题与解答在此次生成前已公开多年，不能排除模型预训练见过这些题。

## 七言短诗

[chinese-poetry 2021 年 12 月快照](https://github.com/chinese-poetry/chinese-poetry/tree/8209a320391809e6fc7bec2055ce8b25ea6f5e68/json)的 58 个唐诗分卷和 [MIT 许可](data/verse/LICENSE.txt)。[《平水韵》2017 年版本](https://zh.wikisource.org/w/index.php?title=平水韻&oldid=854913)取上、下平声部。具体署名、原卷定位、繁简转换及韵字整理见[七言数据卡](data/verse/README.md)。[同题续写](VERSE.md)以 2021 为可核实的最迟时间。它独立于英文诗歌测量和 36 域计数版。

### 四人会议

[AMI Consortium，AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/)的[2017 年人工标注包 1.6.2](https://groups.inf.ed.ac.uk/ami/download/)，[CC BY 4.0](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)。使用 2004、2005 年情境会议的转录及人工标注，按发言时点重编，加入接话主体和两种摘要指示。署名、字段和改动见[数据说明](data/meetings/README.md)。

### 2010 至 2015 年 ACL 附件

[旧档案](data/earlier-layouts/README.md)使用 [ACL 许可说明](https://aclanthology.org/faq/copyright/)列出的 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。只在学术研究中用于外部测试，几何数据与相应逐页记录沿用相同许可。原件、题名、作者和原始年份可查[逐件索引](data/earlier-layouts/publications.csv)。较早材料与 2016 年以后的档案分列。
