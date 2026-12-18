# TuringBench：三阶段协作流程

目标公共仓库：[Prism-Shadow/TuringBench](https://github.com/Prism-Shadow/TuringBench)。当前按“阶段 / 大领域 / 问题类型 / 具体条目”组织，支持多人横向扩展。**候选数据尚未完成真人筛选，不是正式 benchmark 结果。**

已推送至 [work/three-stage-pipeline 工作分支](https://github.com/Prism-Shadow/TuringBench/tree/work/three-stage-pipeline)，[PR #1](https://github.com/Prism-Shadow/TuringBench/pull/1) 为待合并草稿。首次远端核验与 CI 结果保存在 [交付回执](validation/pipeline-delivery.json)；后续提交与检查状态以 PR 为准。

已加入“直接表述”规则：识别正文中的防御性措辞、自证说明、验证记录和多余来源引用，同时保留必要的事实限定与引用。[查阅规则和 16 条对照](validation/direct-expression-001/index.html)，[配置与使用方法](00_methods/direct-expression-v1.md)。Q/D 为新增候选配置，尚未实测证明准确率提升。


## 2022 年前作品与模型产物的对照研究

[Origin24 研究与本机分析工具](research/origin24/README.md)覆盖[领域清单](01_domains/domains.xlsx)的 24 个领域，另含照片、微型图像、语音、Python、学术摘要和开放问答。主研究共 162,252 对历史与模型材料。另有[六类英文写作](research/origin24/GENRES.md)，包括 7,417 份年代可核的历史对照。原选题和人工审核状态保持不变。

优先查年代时，建议使用[加严历史证据的 161,082 对材料](research/origin24/HISTORICAL.md)和[逐对导出方法](research/origin24/EARLY_LINKS.md#逐对核查和导出)。[四组生成器的同题复查](research/origin24/COMMON.md)区分了换模型后仍重复出现的问题和仅见于特定条件的差异。[复算记录](research/origin24/REPLICATION.md)列出各项分析和文件校验值。

可从[原表 24 题的结论与复核方法](research/origin24/FINDINGS.md)、[21 页中文报告](research/origin24/output/pdf/Origin24-report-zh.pdf)、[Excel 结果表](research/origin24/output/Origin24-results-zh.xlsx)、[主要发现](research/origin24/REPORT.md)、[按领域看数据](research/origin24/DATA.md)、[微调集](research/origin24/sft/README.md)或[模型卡](research/origin24/MODEL.md)开始。下载 [explorer.html](research/origin24/explorer.html) 可以离线盲看同题作品和[检查不同生成器的误判](research/origin24/MATCHED.md)。在本机[分析一份素材](research/origin24/INPUTS.md)可查看正反线索、来源条件估计和拒判理由。

[离线复查页](research/origin24/evidence.html)可以查看中文计数说明版 36 个领域的留出测试。按[复查步骤](research/origin24/EVIDENCE_BOARD.md)查看误报、相反证据、[更换模型时的反例](research/origin24/CUE_TRANSFER.md)和来源比例假设对判断的影响。该版用 [51,516 条中文说明记录](research/origin24/sft/counts.jsonl.gz)微调。原表 24 域等权 AUC 为 0.7519，26.97% 有明确判定。部分生成器的[开放问答明显漏判](research/origin24/SCORE_SHIFT.md)，请结合[误报区间](research/origin24/COUNT_ALERTS.md)阅读。

下载[七言续写页](research/origin24/verse.html)可在本机试一首四句七言，核对[历史稿被误报和模型逐字复现原诗的情形](research/origin24/VERSE.md)。另可查阅[观影短评](research/origin24/MOVIE.md)、[应用题验算](research/origin24/ARITHMETIC.md)、[版面偏好](research/origin24/POSTER_PREF.md)和[四人会议](research/origin24/MEETINGS.md)的专题结果。

## 直接查阅

已有 [采集与审核 Skill](.agents/skills/turingbench-curation/SKILL.md)、[散文生成器 Skill](.agents/skills/turingbench-essay-generator/SKILL.md)、[内容检查 Skill](.agents/skills/turingbench-essay-quality/SKILL.md) 和 [散文判别器 Skill](.agents/skills/turingbench-essay-discriminator/SKILL.md)，附安装器、人工审核网页和原始回执核验。内容质量 Q 与来源分类 D 分开。

新增 [HumanTalk 提示词适配与批量审核 v4](00_methods/humantalk-audit-v4.md)，支持六种独立任务、证据校验、模型与提示词对照以及离线复算。四类 Skill 已接入新入口。[首轮对照](validation/essay-audit-004/README.md) 保留两次鉴权失败及开发样例的覆盖问题。

[散文内容校准 005](validation/essay-audit-calibration-005/README.md#暂缓采信第三份答卷后的复算) 已完成 40 条开发对照和 15 篇真实稿件的 Astra 初审。第三份答卷被反馈有误，暂时单列。前两位评审对 6 篇的各项判断和程度完全一致，另 9 篇待定。模型分流试算选出 5 篇优先复核、2 篇抽检。现有数据不足以验证严重错误漏放率，自动放行未启用。

五篇散文扩充的共同写作条件均已确认，五处稿件审核也已接收：两处素材偏离、一处合理细节、两处表达生硬。已对三份稿件完成四处局部修改；人物关系仍有一处错误，相关改稿暂不采用。请看 [当前状态](validation/essay-paired-004/status.html) 与 [修改结果及复现说明](validation/essay-paired-004/repair-001/README.md)，本机只读对照页是 `private/essay-paired-004/repair-001.html`。独立来源仍为五篇；机器检查通过不代表新稿人工验收，正式接受数仍为 0。

两位评审已读完三对新作者散文，在六次来源判断中猜对两次，对七处原句的素材核对有四处选项一致。三组的真人作品都排在同一侧，两位评审看到同一版面。来源判别器尚待校准。协调者可离线打开 `private/essay-paired-003/human-review-001.html` 逐项查阅。[两位评审的结果](validation/essay-paired-003/README.md#两位评审的结果) · [盲评工作台说明](validation/essay-paired-003/index.html)

历史内容检查 Q v2 用完 27 次预算。12 个助手编写的控制样例均符合预期，旧稿与新稿仍有 8 / 23 次输出协议失败。四篇来源样本与审核表保留在原批次。[Q v2 验证页](validation/essay-quality-002/index.html)

最新 [生成实验与查阅页](validation/essay-generator-001/index.html)：只用训练/验证组，局部修订使 7 篇验证稿的客观达标数从 5 篇增至 7 篇。本轮 29 次真实调用；内容代理检查仅 1/7 通过，另有 4 次检查协议失败、2 篇内容疑点，待人工核验。这是生成工作流验证，尚无判别器校准或 RSI 增益。

后续已记录 [三项人工裁定](03_curation/collections/essay-next-001/generated-content-reviews/README.md)：确认“洪雪帆死亡”和“现代书局关闭”是偏离素材编造；“补充法国作家姓名”属于合理细节，是检查器误报。仅针对具体疑点，原始分数保持不变。

后续散文按 [散文选样与共同写作条件 v2](00_methods/essay-sampling-v2.md) 选样，避开高辨识度教材名篇，明确时代背景、正文篇幅及素材要求。[下一批散文候选](03_curation/collections/essay-next-001/index.html) 已补齐 20 篇完整页面正文及时代、篇幅、素材，17 篇可试生成，3 篇试题命中暂缓；已收到 1 位评审覆盖全部 20 篇的整体反馈：质量好、此前不熟悉、素材公平。正式接受数仍为 0。已完成两轮 [散文判别器真实试运行](validation/essay-discriminator/index.html)，请求数为 18 / 10；可比测试对均为 0，判别器尚未校准。

看完已有 AI 成稿后，可按 [两组散文独立盲测试审说明](03_curation/pilots/blind-essay-001/README.md) 生成三份匿名评审包，各交一位未见来源对照的审核者。表格将质量、自然程度、来源判断与原作识别分开记录；汇总不会把弃答或认出名篇当成模型通过。只有两组材料，属于流程试审。实际分发包、答案映射和回收意见位于忽略目录，不随仓库公开。

真人作品选样使用 [10 篇散文试审页](03_curation/collections/public-001/essay-review/index.html)：从《背影》《落花生》《藤野先生》开始，对照原文与提示词，填写保留、修改或排除意见，再下载审阅记录。支持分次填写和导入备份；[操作说明](03_curation/collections/public-001/essay-review/README.md) 写明后续生成、盲测和 RSI 的顺序。这是原有作品的试审表，不新增作品或人工验收数。

查阅页中文现以简体呈现，保留原始文献与校验和。旧版审阅记录可保留选择并转为新版草稿；通用建议与作品引文分开填写。已执行 [三篇散文生成试运行](validation/essay-generation-001/README.md)：DeepSeek 两次正常结束、一次因 token 上限截断，完整输入与失败证据均保留，尚未做正式拟人度计分。

新增 [真人作品与生成任务查阅页](03_curation/collections/public-001/index.html)：首批 49 张来源—任务卡，其中 27 条优质作品候选，涵盖知名作家散文、经典小说及专业视觉作品。作者、原作链接、反推提示词、具体核对项和暂缓原因可逐条查看。另含一般真人对照和待补线索，均独立于旧 1200 题计数；尚未完成独立人工验收。范围与使用条件见 [收集说明](03_curation/collections/public-001/README.md)。

原创候选题另有 [30 题试审包](03_curation/pilots/pilot-001/README.md)：小说、PPT、主动说话各 10 题，附 [试审网页](03_curation/pilots/pilot-001/index.html)、两份独立 Excel 审核表、来源快照和协调者 AI 自查笔记。当前仍为待人工审核，30 题均包含在 1200 道候选之内，与本次真人作品试审分开记录。

下载仓库后，用浏览器打开根目录的 [index.html](index.html)。这是单文件离线查阅页，内嵌 24 类领域、1200 道候选题、评分规则、当前审核记录、交付文件清单和必要文档。可以搜索、筛选、逐题阅读并下载原始题目 JSON，不需要启动服务或连接模型。GitHub 的普通文件页面只展示源码；需下载后在浏览器打开。

页面另列 50 条 HelpSteer2 偏好标注对和早期 36 道原型题，不混入候选题计数。领域总表下还记录了**论文写作尚未覆盖**的缺口，以及按“学科评测组 × 写作环节”扩展的建议；这些建议尚未变成题目。

HTML 是生成时的快照。修改题目、领域或审核记录后，运行 `python scripts/build_reader.py` 重新生成；构建过程会校验题库并重新计算审核状态，不会改写原始题目或调用模型。复制单个 HTML 仍可查阅内嵌内容；页面内的源文件链接需要保留仓库的相对目录结构。维护界面请编辑 `scripts/reader.template.html`，不要直接修改生成后的 HTML。

```text
00_methods/                         方法与生成/审核提示词
01_domains/visual/slide-aesthetics/  问题描述与元数据
02_questions/visual/slide-aesthetics/
  rubric.json                      评分维度与锚点
  questions/                       每题独立 JSON 文件
03_curation/visual/slide-aesthetics/
  reviews/                         实际人机审核记录
  status.json                      本问题的筛选状态
```

同样的路径可扩展到 `writing/fiction`、`social/proactive-speaking` 或新领域。总表从各目录汇总，贡献者不需要手改一个共享巨表。

- [阶段一](01_domains/README.md)：24 类问题，每类一句话。可阅读 [CSV](01_domains/domains.csv) 或 [Excel](01_domains/domains.xlsx)。PPT 审美、长文写作、主动说话是首轮讨论入口；所有差距描述均标为待实测。
- [阶段二](02_questions/README.md)：每类 50 道，共 1200 道原创 AI 辅助候选题，各有评分维度和质量门槛。另迁移 50 条 HelpSteer2 人工偏好对用于文字评分器校准，不把模型回答当作真人作品。
- [阶段三](03_curation/README.md)：结构检查、AI 预审、独立人工审核、修订与保留淘汰记录。当前人工接受数为 0；行为环境仍需实现。

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python -m turingbench.pipeline sync-catalog
python -m turingbench.pipeline check --require-full
python -m turingbench.pipeline review-queue
python -m pytest -q
```

协作方法见 [CONTRIBUTING.md](CONTRIBUTING.md)，研究假设和提示词见 [00_methods](00_methods/README.md)，本轮改动与提交状态见 [PIPELINE_HANDOFF.md](PIPELINE_HANDOFF.md)。原始聊天只作背景，没有放进公开候选库。

## 早期 36 题评测原型

以下是本项目早期评测器的运行说明。`tasks/` 的 36 题仍用于原有协议测试，和新三阶段的 1200 道候选题分开计数；新候选题尚未自动升级成 Harbor/PenguinHarness 可运行任务。

这是面向 community Issue #96 的四领域拟人度评测原型。**当前不是可发布的 benchmark：尚无经独立审核的真人参考、人工盲测结果、多模型完整基线或 RSI 提升证据。** 新增公开真人作品候选是单独的收集批次，未自动绑定到这些原型任务。本地已有任务、评测协议实现、测试和 RFC-0001 索引预览；完整剩余工作见 [HANDOFF.md](HANDOFF.md)，默认选择见 [DECISIONS.md](DECISIONS.md)。

## 当前范围

| 领域 | 场景 | train / val / test |
| --- | --- | --- |
| 深度文字 | 小说、科技博客、架构文档 | 各 3 题 |
| 视觉产物 | 网页、Slides、成片与分镜 | 各 3 题 |
| 群聊 | 协调、接梗、保持沉默 | 各 3 题 |
| 操作行为 | Browser、桌面、游戏 | 各 3 题 |

共 36 个 AI 辅助编写的题干；每个 split 12 题。题干不是人类样本。行为环境、视频生成适配器和多模态裁判尚未实现；现有题干不能据此称为 36 个可运行的完整环境。

已实现的组件包括：任务/产物及来源校验、匿名 A/B 评审包、质量门槛、带证据位置的诊断、人工与模型代理评分分离、固定覆盖率聚合、来源组 bootstrap、成对 Elo、Skill 冻结及验证集选版。来源和评审者身份字段仍需外部审核，程序不能验证人工声明的真实性。

## 本地运行

需要 Python 3.12+。核心评测代码仅使用标准库；测试需要 pytest；渲染需要 Playwright、Pillow、浏览器，以及视频处理所需的 FFmpeg。

```powershell
Set-Location H:\RSI\turingbench
python -m pip install -e ".[dev,render]"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -q
python -m turingbench validate-suite tasks
```

网络不可用时，本机已有测试依赖，可直接使用源码：

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python -m turingbench validate-suite tasks
python -m pytest -q
```

使用本机 Chrome 渲染时设置 `$env:TURINGBENCH_BROWSER_CHANNEL = 'chrome'`。默认 Playwright Chromium 的下载未完成。浏览器可启动的探测已经通过，完整网页、Slides、视频渲染链尚未完成集成验证。

预览索引包已经写入 `H:\RSI\penguin-harness-benchmark\packages`。重新导出必须使用新的空目录：

```powershell
python scripts/export_packages.py H:\RSI\turingbench-preview-next --preview
```

预览缺少公开数据 URL，明确标记为开发材料。正式导出需要真实数据仓库 URL 和 40 位 commit；导出器检查语法，不证明该远端版本可获取或环境可执行。

## 模型与人工评测

`run-model` 支持文字、群聊、网页与 Slides；后两者随后进入实际渲染。视频/操作轨迹不能通过生成文字来替代。

模型客户端读取显式环境配置：`ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_BASE_URL`、`ANTHROPIC_MODEL`，或 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`。两组同时存在时优先前者。环境变量名不代表实际服务商，回执单独记录主机和响应模型。本机实际调用的是 DeepSeek。

```powershell
python -m turingbench run-model tasks/social-coordination-train.json outputs/new-chat-trial --max-tokens 2048
python -m turingbench quality tasks/social-coordination-train.json outputs/new-chat-trial/artifact.json outputs/new-chat-trial/quality.json
```

这两个命令只生成产物并检查客观约束，不产生拟人度结论。官方盲测还需同题真人产物及独立评审。`bundle` 生成公开评审材料和目录外的私有映射；`score` 校验材料、投票和客观门槛；`aggregate` 要求完整任务清单。参数见 `python -m turingbench --help` 和对应子命令帮助。工程演示必须显式使用 `bundle --fixture`，其结果不能进入正式报告。

`judge-text` 只支持文字/事件；不支持图像和视频时会拒绝评分。模型代理结果不是人工图灵通过率。正式人工面板要求至少三位不同评审，真实独立性还需要招募和审核记录。

## 实验记录与限制

早期两次真实模型连通探测保存在 [validation/model-smoke](validation/model-smoke)：一次群聊通过现有客观约束；一次网页在输出上限截断并保留为失败尝试。后续 [三篇散文试运行](validation/essay-generation-001/README.md) 单独记录，两个正常结束、一个截断。两批均无拟人度评分，费用未核定，不构成完整模型基线。

[PROTOCOL.md](PROTOCOL.md) 说明分数含义；[validation/report.json](validation/report.json) 与 [validation/pytest.xml](validation/pytest.xml) 保存早期验证；[HANDOFF.md](HANDOFF.md) 记录当时未完成的验收项。当前分支与 PR 状态见页首；尚未运行 PenguinHarness RSI 或发布正式 benchmark。

代码和原创任务声明 Apache-2.0；后续真人作品需各自的明确授权。2021 年同名 TURINGBENCH 数据未打包进本项目，不继承聚合站的许可声明。
