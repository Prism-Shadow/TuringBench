# 如何复核和重做研究

[快速使用](README.md) · [数据卡](DATA.md) · [来源限制](SOURCES.md) · [模型卡](MODEL.md) · [研究方案](PROTOCOL.md)

根据要回答的问题选择一条路径。前两项只读本仓库，可以离线运行。命令从完整仓库根目录运行，`python` 指当前虚拟环境的可执行文件。Windows 上也可以用 `.\.venv\Scripts\python.exe`。保留原始换行和二进制文件。

| 要做什么 | 输入 | 额外下载 |
|---|---|---|
| 核对文件、工作簿、训练集、权重和已保存结果 | 本仓库和 Python 包 | 无需原件或基础模型 |
| 重算统计结果、区间和表格 | 公开观察值、预测、开发和校准记录 | 只需运行依赖 |
| 重新微调跨域模型 | 已发布训练测量和开发分组 | 固定版 Qwen3-0.6B |
| 重新生成作品、恢复原稿输入并训练读文模型 | 各源档案、模型、渲染环境、分组规则 | 完整运行需数百 GB，另留出临时空间 |

[同题多稿检查](MATCHED.md)可用 `python -m turingbench.origin.replicate matched-review matched-counts` 重算。先核对题号、来源和生成组，再比较全部得分、判定、汇总和区间。离线页面生成时另用纯 Python 对照逐题分数和每种判定的计数。

[同分数段换生成器实验](SCORE_SHIFT.md)可用 `python -m turingbench.origin.replicate shift-review shift-counts` 重算。它只用已保存的预测和校准资料，无需原文。先前的分档来源和本次同题重跑批次可能略有差别。

## 一、先查完整性

建议使用 64 位 Python 3.12。已运行 Windows 的 `setup.cmd` 时，可直接用仓库内虚拟环境。其他情况可用 `uv sync --locked --extra origin --extra dev --extra origin-pdf --extra origin-model`，或按[首页](README.md)用 pip 安装。运行原仓库测试还要安装 `.[dev]`。

```sh
python -m turingbench.origin.release
python -m turingbench.origin.release --deep
python -m turingbench.origin.export_sft verify
python -m turingbench.origin --sample personal-essay --replay --json
```

- [校验清单](SHA256SUMS)涵盖本研究的代码、数据、模型增量、结果、说明、测试、工作簿、领域 CSV、项目配置及锁文件。用完整检出版本运行。研究目录中自行新建的文件也会报差异。只读核验无须传 `--write`，该参数用于维护版本并重建清单。
- 深度检查重新读取配对表，核对领域表第 9 至 32 行、数据分区、微调记录、增量张量形状与个数、离线预测键、可公开材料、CIFAR 映射及 HTML 等。它不能核实作者身份，也不能代替重新训练。
- `--replay` 根据匿名测量值查找已保存的证据编号和原始分差，再做解释与校准。去掉它会使用本机模型。单份和批量推理可能不同，详见[平台核验](PORTABILITY.md)和[实际差异](results/portability.json)。

## 二、独立复算统计结果

[逐项核对记录](REPLICATION.md)给出独立运行环境、各项结果摘要和对比方法。运行 `python -m turingbench.origin.replay_audit ../origin24-verification` 可对保留的复算文件做第二次核查。部分运行传 `--partial`，只有维护者为更新报告时才需要 `--publish`。

`--list` 标出每项预期输出是否齐全。只想核查已有完整文件的项目时，可用 `python -m turingbench.origin.replicate --available --output ../origin24-present` 比对已有结果，未验证的项目列在 `not_verified`。此选项只检查预期输出是否就绪，任一计算错误仍会报错。正式全量核查请省略 `--available`。

```sh
python -m turingbench.origin.replicate --list
python -m turingbench.origin.replicate pairing chronology books qa-history qa-additional qa-cache scope quality
python -m turingbench.origin.replicate page-history period period-scores languages
python -m turingbench.origin.replicate early-links linked-scores historical-outcomes
python -m turingbench.origin.replicate consistency common-directions
python -m turingbench.origin.replicate archive-selection archive-supervision archive-reader
python -m turingbench.origin.replicate cross text length uncertainty
python -m turingbench.origin.replicate service service-trace form catalogue writers writer-phrases
python -m turingbench.origin.replicate boundary boundary-lengths boundary-stories
python -m turingbench.origin.replicate fed anchor-review translation-ratings translation-scores translation-spacing explanation-stability
python -m turingbench.origin.replicate selection group-alerts leads link-access length-budget
python -m turingbench.origin.replicate passages passage-edits passage-news agreement
python -m turingbench.origin.replicate teams team-detection team-gaps chart-readers ending
python -m turingbench.origin.replicate wordplay pun-selection indirect support support-choices genres technical learner word-checks cinema
python -m turingbench.origin.replicate --output ../origin24-verification
```

带分析名的命令只跑所列部分。最后一条重算整个列表，并在指定的**新目录**保留结果与 `verification.json`。如只想看校验日志，可省略 `--output`。使用 `--list` 查看每项对应的模块名、命令和文件数。

[复算程序](../../src/turingbench/origin/replicate.py)将资料复制到临时目录。每项开始前移除该项的预期输出，在离线模式下用新进程重建，逐文件比较，后面的任务继续使用冻结版输入。`identical` 表示字节相同。`numeric` 表示 JSON 或 CSV 的内容结构相符且数值在绝对或相对 `1e-8` 容差内。`differences` 非空、缺文件或子进程失败会令命令报错。区间依赖[分组和配对规则](ANALYSIS_PLAN.md)。重新算同一批分数不能提供独立外部验证。`learner` 只使用分组总量重算，不含个人数据。逐个输入重新推理需按[学习稿方案](LEARNER_PLAN.md)另行取得原始资料。

要单独复核文字校准的数值差异，可运行 `python -m turingbench.origin.refit_check`。[Python 3.12 的一次复拟合](results/refit-win312.json)覆盖 121,056 个输入版本，最大概率变化低于 0.000000001，没有方向变化。版本包括同一材料的多种截取，不能当成独立作品。

### 独立核对年代和导出筛选结果

[逐对筛选](PERIOD.md)只用标准库和仓库内已经核验的判据。第一条显示一对历史摘要在原训练中的用途，第二条在新目录写出可复查的索引、测量和已公开的监督行。加 `--index-only` 只写索引。目录不得已存在。

```sh
python -m turingbench.origin.period lookup d33725cafc1f603044395851 --domain abstract
python -m turingbench.origin.period export --policy archive --out ../origin24-archive
```

## 三、从已经发布的数据重新微调

只做跨域模型时无需下载原件。基础模型及两种视觉编码器的清单在 [models.json](sources/models.json) 中。训练默认用 CUDA，需使用与加速卡匹配的 PyTorch。初次排查可先跑很小的一次训练。下列两条训练命令各自从基础权重开始。

```sh
python -m turingbench.origin.fetch --model student
python -m turingbench.origin.fetch --model student --verify
python -m turingbench.origin.finetune --device cpu --domains personal-essay --cap 4 --dev-cap 2 --batch 2 --accumulate 1 --epochs 1 --skip-zero --output outputs/small-training
python -m turingbench.origin.finetune --output outputs/cross-study
```

用 [data/supervision](data/supervision/) 的分组折外提示和独立开发集选轮。代码直接从训练分区组装输入，等价的可读提示另见 [sft](sft/README.md)。在 `outputs` 的新目录中查看 `history.json` 和各轮增量。上面两条命令均不替换已发布权重。请勿直接在发布树内用 `--publish` 或运行会重写默认结果的训练、校准和汇总命令。替换模型后也需要重做后续评分和校准。

| 路径 | 每域训练上限 | 每域开发上限 | LoRA 秩 | 初始学习率 | 批量 × 累积 |
|---|---:|---:|---:|---:|---:|
| [中文计数说明](COUNTS.md) | 1,100 对 | 72 对 | 8 | 0.00015 | 4 × 15 |
| [统计表](model/training.json) | 2,600 对 | 96 对 | 8 | 0.00015 | 12 × 5 |
| [原文](model/training-direct.json) | 2,000 对 | 96 对 | 16 | 0.0001 | 6 × 10 |
| [历史版原文](data/archive-text/README.md) | 2,000 对 | 96 对 | 16 | 0.0001 | 6 × 10 |
| [逐段](PASSAGES_PLAN.md) | 3,000 题，每题最多两段对 | 128 题 | 16 | 0.0001 | 12 × 5 |

跨域和原文实验分别训练 4,128,768 与 8,257,536 个参数。主训练种子 743359，均跑两轮，开发集选轮。训练和测评细节见 [finetune.py](../../src/turingbench/origin/finetune.py)。原文、历史版及逐段模型的完整训练需要重建受限原文和处理索引。仓库只包含获准公开的正文、匿名位置和测量值，无法从匿名位置还原私人原文。训练上限和实际条目以各自训练记录为准。

[历史版](ARCHIVE_FIT.md)在 `archive-text` 阶段使用独立工作目录。重建原始语料、来源标记、主任务和各留出生成器回答后，`archive_fit prepare` 重新拟合统计参照及折外监督，`archive_fit train` 从同一基座开始。该工作目录须有完整原文，训练增量、校准参数与主版本分开保存。可用 `python -m turingbench.origin.archive_supervision --verify --trained` 只核对公开文件。有已生成的私有训练文件时加 `--match-private` 再检查真实提示和分词。

### 重做中文计数说明

使用独立工作副本，`counts_train` 会写入副本的模型目录，`counts_infer` 会重新生成逐项读数，`counts_study` 会更新校准和结果。不需要另取原文。基础权重按前面的命令准备。初次核对随附材料可只执行 `counts_fit --verify`、`counts_infer --inspect` 和 `counts_check`。

```shell
python -m turingbench.origin.counts_fit --verify
python -m turingbench.origin.counts_infer --inspect
python -m turingbench.origin.counts_train
python -m turingbench.origin.counts_infer
python -m turingbench.origin.counts_study
python -m turingbench.origin.counts_check
python -m turingbench.origin.score_shift counts
python -m turingbench.origin.matched counts
python -m turingbench.origin.counts_alerts
python -m turingbench.origin.cue_transfer
python -m turingbench.origin.counts_board
```

`counts_fit` 去掉 `--verify` 时重新生成 36 个参照表和原 30 域的[训练文件](sft/README.md#中文计数说明的完整训练集)。训练和推断都以 GPU 为默认，可用 `--device cpu` 做小规模核对。需要减少单批显存时可用 `counts_train --batch 2`，脚本会把每次梯度更新的目标批量保持在 60 件。推断按领域写入完整记录，权重和输入依赖相同时复用已有结果。要检查每一个模型输出，请在新的研究副本内运行，比较[数值审计](../../src/turingbench/origin/counts_check.py)及在本机生成的预测文件。不同设备、精度和批量会影响分差、并列首选及边界判定。仅重算已保存的得分和区间可运行 `python -m turingbench.origin.replicate counts`。

用 `python -m turingbench.origin.replicate shift-counts matched-counts counts-alerts` 可从已保存测试记录复算[同分数段换生成器](SCORE_SHIFT.md)、[同题排序与实际判定](MATCHED.md)以及[两种方向的提示正确率](COUNT_ALERTS.md)。这些分析均不参与选轮次、校准或逐件判定。

[同档复查](CUE_TRANSFER.md)只需要公开的训练参照、测试测量及替换设置。`python -m turingbench.origin.replicate cue-transfer` 可把复算结果写入独立目录。最后一步 `counts_board` 将逐条测试记录、校准信息和复查计数写入[离线页面](EVIDENCE_BOARD.md)，只用 Python 标准库。复核现有页面可使用 `release --deep`，无需改写原件。

[重选后的同题对照](ARCHIVE_FIT.md)和[解释稳定性](STABILITY.md)可用 `python -m turingbench.origin.replicate archive-reader explanation-stability` 复查。先重算 12 个校准文件、同题分数表和整组联动的删域检查，再核对展示顺序、试删和三种方向间的转换。

[证据监督的训练对照](SUPERVISION.md)可用 `python -m turingbench.origin.replicate training-contrast` 复核两种初始化、两种训练方式、原生成稿及替换稿。它使用已保存分差，重做每臂校准和按来源组同步的区间估计。完整重训的 `training-contrast` 阶段沿用最初的跨域与原文增量，另做六次对照训练。

## 四、从档案重新运行

**先读[来源登记](SOURCES.md)**。按数据集确认适用条件，并选择需要的部分。原档案、下载回执、本地日志和工作缓存不要提交。原始下载源包括旧二进制文件、文档、视频和代码，请在隔离环境中处理。编程题使用预算受限的 WebAssembly 运行环境。网页研究在禁用页面脚本和额外联网的浏览器中渲染本地材料。

### 环境和清单

采集与生成运行在 Windows 64 位、Python 3.11、32 GB 内存和单张 12 GB RTX 5070 上，使用 PyTorch 2.10.0+cu128 和 torchvision 0.25.0。原仓库发布包要求 Python 3.12 及以上。若要尽量匹配研究进程，可独立准备 3.11 的源码环境，直接将 `src` 加入 `PYTHONPATH`，保留项目本身的版本要求。直接依赖见 [requirements-study.txt](requirements-study.txt)，该文件未锁死所有底层库、驱动和系统字体。先安装适用于研究设备的 PyTorch 和 torchvision。下列为 PowerShell 示例。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONUTF8 = '1'
python -m pip install -r research/origin24/requirements-study.txt
python -m playwright install chromium
python -m turingbench.origin.workflow plan
python -m turingbench.origin.fetch --all-data --list-only
python -m turingbench.origin.fetch --model labse q25 q4 phi qvl student ministral clip dino --list-only
```

使用已安装的兼容浏览器时可以把 `TB_CHROME` 指向可执行文件。更换浏览器、字体或编解码器可能让渲染结果发生变化。`fetch --study navigation --list-only` 只看一项的规模，去掉 `--list-only` 后下载到当前目录的 `raw`，加 `--verify` 则只核对现有文件。基础权重由 `fetch --model` 放入 `models`，读取时可用 `TB_MODELS` 指定相应父目录，或用 `TB_STUDENT` 单独指定 Qwen3-0.6B。工作流默认设置 `HF_DEACTIVATE_ASYNC_LOAD=1`，用于减少 Windows 上多模型并行读入权重时的内存压力。图表资料部分条目用公共 GitHub 项目编号定位，遇到公共接口限流且本机已配置 GitHub CLI 时可设置 `TB_USE_GH=1`。

原件索引有 7,069 项，按字节相加为 206,180,030,137。另计模型、浏览器和运行缓存，训练中还要给临时文件与中间检查点留出空间。复核早期页面时可用 `python -m turingbench.origin.fetch --study period page-history writers --verify` 对照 1,403 份原件。去掉 `--verify` 才会取件。核对年代时需要进一步检查存档时间和内容，参见[复核步骤](PERIOD.md)。

### 独立工作目录

[workflow.py](../../src/turingbench/origin/workflow.py)按阶段列出运行顺序。工作区要与检出目录分离。首次使用新空目录。恢复同一轮时，检查工作目录的 `origin24-inputs.json` 是否仍与当前的清单及工作簿匹配。

```powershell
python -m turingbench.origin.workflow plan --start fetch --stop verify
python -m turingbench.origin.workflow run --workspace ../origin24-build --start fetch --stop verify
python -m turingbench.origin.workflow run --workspace ../origin24-build --start access --stop paired
python -m turingbench.origin.workflow run --workspace ../origin24-build --start references
```

- 首段抓取档案、模型及 [llama.cpp 运行库](sources/challenge.json)并逐件验证。三个补充生成器使用 b13385 版的本机服务，全部工作流按 Windows CUDA 环境构建。单独运行 `challenge_generate` 时可用 `--binary` 指定相同版本程序。文件名、大小、散列或原站访问有问题时先查看日志，不能擅自换同名样本。
- 第二段建立历史样本、生成任务对照、核对程序断言及素材来源、建立分区、统计质量指标和公开可读子集。程序只向工作区的 `build` 写新研究结果。`raw`、`work`、`models`、`origin`、`logs` 分别放原始材料、加工结果、权重、回执和运行记录。
- 第三段依次拟合参考模型、生成折外训练目标、微调并校准、复核来源评分，再执行行为、视觉、留出模型、编辑、语音及训练对照等追加实验。阶段依赖上游产物，跳到 `direct` 或 `passages` 前要保留相同的输入档案和运行环境。
- `--start`、`--stop` 可用整段名称或 `plan` 列出的命令号，均含边界。故障后先查看 `logs`，修复原因再从该命令开始。部分任务可按样本续跑。未提供任意学习步恢复，重新训练应另存完整轮次。
- 结果索引按年份、题号及分组规则链接。固定随机种子不能消除 GPU 运算、采样、批次、浮点库和操作系统差异。本文列出的路径是按实际实验步骤整理的重建入口。完整研究分多次采集和运行，未从另一台全新机器独立复制全流程。

[中文观影短评](MOVIE.md)的档案用 `python -m turingbench.origin.fetch --study movie-opinions` 获取。`movie-opinions` 工作流先核查 2017 版 DMSC 和 C-ReD、构造独立词频表、比较十种提示，再把同片相反评价分别交给三款本机生成器。使用原先的 `review` 和 `counts` 权重检验体裁变化。`python -m turingbench.origin.replicate movie-published movie-continuous movie-controlled movie-detector` 可用工作区内的发布文件复算各项统计，无需原评论或大模型。

## 重排中文报告

[图表摘要](output/pdf/Origin24-report-zh.pdf)使用实际发布的统计表、固定选例和人工核对的文字。没有训练或下载材料的步骤。版式脚本从现有文件读取 30 域结果和文字截取实验，并核对分区及多重校正计数。解说、案例和部分专题数值按本版研究结果写在脚本里。替换语料或重训后须逐项核对，不适合直接发布新实验。

在有 Noto 简体中文可变字体的 Windows 上，从仓库根目录运行下列命令。脚本通过自身的依赖声明使用 FontTools 4.60.1 和 ReportLab 4.4.9，临时生成三种静态字重。移除 `--output` 会覆盖仓库中的 PDF。其他系统把 `--fonts` 指向存放相同文件的目录即可。

```powershell
uv run --python 3.12 research/origin24/print_report.py --fonts "$env:WINDIR\Fonts" --output ../Origin24-copy.pdf
```

本次排版的 `NotoSansSC-VF.ttf` 和 `NotoSerifSC-VF.ttf` 的 SHA-256 依次为 `763146584cf0710223441356b4395e279021b0806c196614377a7a0174ae074a`、`a4aed9985a5916fbf6690456f8732a9fccd517938e353165d4142b4f11a39280`。字体库版本变化可能改变换行。

[版面读者选择](POSTER_PREF.md)可在不下载旧图片时复算。`python -m turingbench.origin.poster_preference` 从发布的图像测量、题号、匿名票数和训练监督算出四组结果。若需从图片重新提取，先执行 `python -m turingbench.origin.fetch --study poster-votes`。下载器先校验研究网页，再在本地解析带原众包用户名的图片地址。完整的 `poster-preference` 步骤需原海报工作目录和两个视觉模型。

## 历史网页眼动

用 `python -m turingbench.origin.replicate webpage-baseline webpage-gaze` 在临时目录按匿名格子计数、页级测量与冻结的视觉模型答案重算[网页注视对照](GAZE.md)。第一项会按站点重新拟合五折多项逻辑回归。它不需要下载截图。重新解析与生成须在工作目录取得 `python -m turingbench.origin.fetch --study webpage-gaze` 的原件，使用 `workflow` 的 `webpage-gaze` 阶段。`gaze_archive` 从原作者的 MAT 数据核对顺序、像素范围与图片。`gaze_predict qvl` 和 `gaze_predict ministral` 生成匿名的位置选择，显存不足可增加参数 `--batch 1`。`gaze_study summary` 复算交换时段、错配图片和按站点聚类的结果。两套图像模型沿用[盲评设置](PROTOCOL.md)。

## 输入距离与误判

`python -m turingbench.origin.replicate typicality typical-transfer typical-limits` 在临时目录重建 66 份分领域参照，重算两种留出对照、换生成器和生成上限的[距离诊断](TYPICALITY.md)。[逐件距离排名](results/typicality/diagnostics.jsonl.gz)的 `sources` 下保存各自的概率、实际方向和到两类参照的尾部排名。[上限两版的测量](results/typicality/limit-measurements.jsonl.gz)与[长度实验](BUDGET.md)共用题号和生成器。需要重新提取时，运行 `workflow` 的 `typicality` 阶段，依赖已有计数版、文字迁移和上限重跑阶段的输入。

## 四声部曲谱

[四声部音乐复算](CHORALES.md#复算)可以从已发布的曲谱片段、逐曲计数或 28 个原始文件开始。`python -m turingbench.origin.replicate chorale-measures chorale chorale-boundaries` 会重建连通分组、重做两套五折拟合、整组剔除、区间和时值敏感性分析。完整工作流名为 `chorale`，另由底本核查 14 处历史标记附近的延长和段落线，并生成离线页。单独的 `node research/origin24/check-music.cjs` 用 Node 20 或更高版本核对全部 25,474 份片段。

## 句尾与选择实验

- `python -m turingbench.origin.replicate ending` 用[匿名预测](results/ending/)重建[句尾变化表](ENDING.md)，核对每个长度、标点状态、支持证据、判定与分数变化。原文重建阶段名为 `ending`，需要主文字配对与[放宽长度上限的生成](BUDGET.md)。运行 `ending_inputs infer --threads 6` 时使用 CPU。相同片段及试删输入共用结果。
- `python -m turingbench.origin.replicate choices-baseline choices` 从分组汇总和固定模型读数复算[两选游戏](CHOICES.md)。从源数据开始，先 `python -m turingbench.origin.fetch --study choices` 取得两份历史记录，再看 `workflow` 的 `choices` 阶段。它从当前动作之前的记录重建选择状态，比较两种方差设定和两种网格，生成原剩余步数及只剩一步的提问，轮换字母及显示位置。

## 桌面文档切换

[文件去向及是否切换](RESUME.md#复查)的 `resume` 阶段紧随 `saves`，需要同一私有工作区中的 85 份分包计数。科学研究用途按原档案条款执行。仓库只存聚合结果。单元测试用虚构记录核对时间顺序与概率统计。两次独立拟合得到的区间与版本差异见专题。

## 同句不同前文与词语变化

运行 `python -m turingbench.origin.replicate arithmetic-history arithmetic` 用已存等式与答案复算[应用题](ARITHMETIC.md)的两份报告。另从 2021 年原文件开始时，先用 `python -m turingbench.origin.fetch --study arithmetic` 取得四份文件，按工作流的 `arithmetic` 项依次执行。两种指令共享题号，提交给模型的是题目和格式要求。公开表不保留非算式的自由文字，不能逐词复核那些格式意外的作答。

`python -m turingbench.origin.replicate referents-baseline referents twins` 分别复算[对话中的位置规则、指代判断和成对句判断](COREFERENCE.md)，只读匿名任务和冻结的候选字母分数。需要重建时在独立工作区执行 `python -m turingbench.origin.fetch --study referents twins`，再看 `workflow` 的同名两阶段。英文对话按[作者的非商业条款](SOURCES.md#指代与成对语境)使用。

### 单份与批量推理

[部署抽查](PORTABILITY.md)中的计数说明版可以用 `python -m turingbench.origin.replicate counts-devices` 从保存的 CPU 单份、GPU 单份和批量记录，重新生成所有差异和逐件判定变动。不需要下载模型。重跑单件推断时先按上文准备好基础权重，在独立研究副本依次执行 `python -m turingbench.origin.counts_devices cpu`、`python -m turingbench.origin.counts_devices cuda` 和 `python -m turingbench.origin.counts_devices summary`。

用 `python -m turingbench.origin.replicate verse-history verse verse-fit verse-control` 可重算[七言续写](VERSE.md)的历史对照、续作表现、来源估计、打乱标签对照和双方都押韵的子集。用 `python -m turingbench.origin.verse_page` 可从这些结果重建[离线七言续写页](verse.html)。完整重建前另装 `.[curation]` 以固定 OpenCC 版本，按 `python -m turingbench.origin.fetch --study verse` 下载 60 个快照文件。`verse` 工作流先处理底本，再使用三款固定的量化生成器。已发布的数字复算不需要再次取用 GitHub 或维基文库。另装 `.[curation]` 后也可从命令行运行 `python -m turingbench.origin.verse_fit --text "床头锦衾班复班，架上朱衣殷复殷。空庭朗月闲复闲，夜长路远山复山。"`，核对历史档案中一份被误报的作品。

### 四人会议

[四人会议](MEETINGS.md)使用的字段和许可见 [AMI 数据说明](data/meetings/README.md)。`python -m turingbench.origin.fetch --study meetings` 获取人工标注包。`meetings` 工作流重建历史机会、保存在本地的转录输入及各模型的二选一分数。只用公开标签和分数可运行 `python -m turingbench.origin.replicate meetings-history meetings`。

### 历史版面与选项顺序

[三块文字的位置](PLACEMENTS.md)用 `python -m turingbench.origin.replicate placements-fit placements-later placements-earlier` 从数值线框重新训练小型分类器、校准、重算新旧两批测试。完整重建先完成 `conference` 工作流，下载 `python -m turingbench.origin.fetch --study earlier-layouts`，再执行 `placements` 工作流。`layout_fit` 只读取较早批次的目录与作者编号来排除在两个年代都出现的作者。下载文件的许可见[较早会议档案](data/earlier-layouts/README.md)。

[纠错与网格](ORDER.md)已有选择记录时，可用 `python -m turingbench.origin.replicate choice-order` 复算排列、得分和共享前缀核对。

[四组同题的年代与长度复核](COMMON.md)同时需要 `consistency` 和 `historical_outcomes` 的结果。从头生成时请先完成四组同题比较，复算公开表则已提供两项输入。

[旧网址补查](EARLY_LINKS.md)在原始 `period` 组之后执行，需补取 `early-links` 的 70 份副本。[历史子集的任务比较](HISTORICAL.md)同时需要原版主表和译文数字勘误。先验证主表，再分别重算两版并检查每个来源组的影响。仅从公开标记核查可运行 `python -m turingbench.origin.replicate early-links linked-scores`。同一组命令不会重写首轮的日期结论或重新训练。

## 不借助统计模块核查读者结果

运行 `python -m pytest -q tests/test_origin24_recommendations.py` 可单独核查[读图](CHART_READERS.md)和[双关](PUNS.md)。测试只需基础开发环境。它按题号重新构造排列，把 37,608 次模型选择的各选项读数还原到原始顺序，核对两种轮换和总选择。再从匿名问卷重建各选择对应的正确率、用时和评分均值，不调用两项研究的统计模块。检查的资料与主程序来自同一档案，未独立组织读者研究。

[词句核对](WORD_CHECK.md)的公开文件用 `python -m turingbench.origin.replicate word-checks` 重算。[等待记录的过滤](TEAMS.md#把记录条数和覆盖时间分开看)用 `python -m turingbench.origin.replicate team-gaps`。两项均保留分母与首次读数，用再读同一材料得到的差异检查判别稳定性。

[对话指代和成对语句](COREFERENCE.md)的选择数可运行 `python -m pytest -q tests/test_origin24_pronoun_replay.py` 独立复核。这个测试只读取匿名标签、选项分数和发布统计。它直接对照两次相反排列，在 60,690 次对话题和 130,368 次成对句呈现中重算单题与整对结果，检查没有前文时是否真的共用同一输出。无需下载原始对话。
