# 三阶段目录交接

2026-12-03，Asia/Shanghai。本记录接续早期 HANDOFF.md；最新范围是公共 TuringBench 仓库的三阶段协作流程，采用多层目录。原始聊天仅作为背景参考，没有公开或转作真人样本。

## 2026-12-13 散文盲评和素材核对已收回

5 个导出文件归入 2 位评审各自的完整答卷，共 6 次来源判断、14 个素材核对判断。两人猜对来源 2/6 次。7 处原句中 4 处选项一致，2 处有一人选「判断不了」，1 处存在两个不同的明确判断。下一轮要把同组作品左右对调后分给不同评审，并在共同写作条件中补明写作者需要知道的事实。本机逐项页位于 `private/essay-paired-003/human-review-001.html`。[匿名汇总与复算方法](validation/essay-paired-003/README.md#两位评审的结果)

## 2026-12-12 散文盲读与逐句核对

Q v3 对全部 11 篇既有长稿返回有效证据，新写的六条语义控制只答对一条。三个新作者各组成一对篇幅匹配的匿名稿，双方都通过 Q 的有一对，来源判别器在六篇中仅给出一次明确判断。已冻结 33 次调用的回执。下一次真人操作从本机 `private/essay-paired-003/index.html` 开始，先盲读三组，锁定后核对七个原句。协调者收到导出文件后按同一代号登记。生成器修订仍使用训练反馈，独立裁判的诊断保留在评测端。[复核与接收命令](validation/essay-paired-003/README.md)

## 2026-12-06：散文来源与可复核判别器

最新完成 [内容检查 Q v2](validation/essay-quality-002/README.md)：7 个旧稿回归 + 12 个助手编写控制样例 + 4 个新作者任务，实际 27 / 27 次调用；15 / 23 次检查协议有效，整体工程门槛未通过。控制样例 12 / 12 一致不等于真人语义准确率；4 份新稿仅 1 份篇幅达标，内容检查均协议失败，不能放行。8 次失败均有证据数超限，其中 4 次缺字段；旧稿原始回复还与两条已有人审缺陷裁定冲突。没有重跑或重算旧记录。新来源卡在 `03_curation/collections/essay-quality-002/`，人工质量、熟悉度、素材公平性仍待审。本机 `private/essay-quality-002/review.html` 可部分导出 16 项明确选择，旧三条裁定只读。新增第四项 Skill `turingbench-essay-quality`。下一步先修输出结构和语义边界，再留新材料验证；D 校准和 RSI 尚未开展。

生成稿人工反馈已记录三项：洪雪帆死亡、现代书局关闭均为编造关键事件；补充法国作家姓名为合理细节。记录在 `03_curation/collections/essay-next-001/generated-content-reviews/`，不改原始 1/7 模型内容通过率，不增加独立评审人数。含全部三项裁定的新本地快照为 `private/essay-generator-001/reading-reviewed-002.html`；这三条疑点均已审完，其余检查协议失败仍待处理，后续校准须换独立验证材料。

后续完成 [生成器 001](validation/essay-generator-001/README.md)：训练 v1、单篇训练复测、冻结 v2 验证累计 29 次真实调用；10 篇不同作品、11 次运行。验证客观达标由 5/7 升至 7/7，内容代理检查 1/7 通过，4 次证据协议失败、2 篇内容疑点。未动 test、未追加判别器调用。新增第三项 Skill `turingbench-essay-generator`，本地全文查阅页为 `private/essay-generator-001/reading.html`；下一步是人工核对 AI 成稿及内容检查疑点，不重复审核原来 20 篇真人作品。

新增 essay-next-001：20 篇 / 7 作者组，17 篇可试生成、3 篇试题命中暂缓；完整页面正文与素材提取保存在忽略目录，公开元数据、共同条件、CSV 和离线查阅页。20 次提取响应与助手修订独立保留，人工接受仍为 0。

两个真实判别器试运行已执行，实际请求数 18 / 10。生成末稿篇幅合格分别 1/6 与 1/4；可比测试对均为 0，未校准。原始代码与配置冻结，独立核验通过，详情见 [实验交接](validation/essay-discriminator/README.md)。121 项自动化测试通过；旧 public-001 数据与上一轮真人反馈没有改算为新成果。

两个项目 Skill 在 `.agents/skills/`，安装器可复制到用户 Skill 目录。新本地审核页在 `private/essay-curation-002/reviewer-01.html`，支持分次审核。后续已收到一位评审对全部 20 篇的整体选样反馈：质量好、此前不熟悉、素材公平；匿名记录存于集合的 `qualitative-reviews/`，原话和范围确认留在私有回执。正式接受与判别盲测数未增加，三篇试题命中仍暂缓。下一步优先训练组稳定成稿、不同生成家族与新作者测试，尚未启动 PenguinHarness RSI。

## 结构与实际数量

- `00_methods/`：生成领域、编写题目、人机审核的提示词与边界。
- `01_domains/<family>/<problem>/`：4 个大领域、24 个问题类型的定义。Excel/CSV/JSON 总表均从各目录聚合。
- `02_questions/<family>/<problem>/questions/<id>.json`：每类 50 题，共 1200 道 AI 辅助候选；每类同级一个 rubric。共有 60 个声明的来源组，其中仍有大量模板/参数变体，不能据此声称统计独立。
- `02_questions/calibration/helpsteer2/`：另行迁移 50 条带人工偏好标签的模型回答对，固定上游 revision，保留 CC BY 4.0 许可与署名。未进行完整评分器校准。
- `03_curation/<family>/<problem>/`：局部状态与不可覆盖的审核记录。全局有审核队列和状态报告。
- 老的 `tasks/`、评测器和 36 题索引预览保留。它们与三阶段候选库分别计数。

首轮重点入口是 PPT 审美、小说/长文写作、主动说话。目录内补充了具体观察项、反例与避免评分投机的方法。聊天中的模型品牌体验与未复现实验分数未当作事实。

## 已执行验证

1. 本地 45 项 pytest 测试通过，含原有 28 项和新增流程测试；详见 `validation/pipeline-pytest.xml`。
2. `check --require-full` 确认每类恰好 50 题，总计 train 720、val 240、test 240；同一声明来源组不跨 split。目录新增阶段一条目可在题目尚未补齐时正常汇总。
3. Excel 已实际导出、渲染、重新导入检查；24/1200/0 三项汇总正确。修改候选数的内存副本后合计随之变化。字体、打印、公式与双向冻结检查通过。未在桌面 Excel 进行人工交互测试。
4. 一次真实 DeepSeek AI 预审返回 accept，同时指出两处题干问题。其中一个引文属于 quality_requirements 却标成 prompt，首次因此拒收。程序按唯一逐字匹配修正了字段指针，保留原文、判断、理由和修正记录后入库。原始响应与请求回执在 `validation/pipeline-ai-review-fiction-001/`。这不是人工审核或偏好校准结果。
5. 人工审核 0、人工接受 0。300 道行为题仍缺环境，其他 900 道待人工筛选。`export-curated` 实际导出 0 题，publication_ready=false。
6. 初始扁平生成文件已搬到忽略的 `outputs/pipeline-layout-migration/`，避免两个数据入口。种子生成器现在只补缺失文件，不覆盖已有贡献者编辑。

## 本地与远端

2026-12-04 更新：已接受 `passengerxuhongli` 的仓库 Write 邀请，并成功推送 [work/three-stage-pipeline](https://github.com/Prism-Shadow/TuringBench/tree/work/three-stage-pipeline)。[PR #1](https://github.com/Prism-Shadow/TuringBench/pull/1) 为待合并草稿。首次核验提交为 `f57de9d`，远端 Git tree 与本地一致，GitHub Actions 已通过；后续提交的 CI 状态以 PR 为准。

此前 2026-12-03 的权限快照为 pull=true、push=false，保存在交付回执的 previous_remote_check 中。源码工作目录仍为 `H:\RSI\turingbench`，本地分支为 `work/three-stage-pipeline`，基于真正的 TuringBench 上游 `39099e2` 初始化提交。上游默认分支尚未合并这份改动。

本轮推送和首次远端核验写入 `validation/pipeline-delivery.json`，本地补丁作为备用交接。旧 `H:\RSI\penguin-harness-benchmark` 是另一个仓库快照，不应与当前数据仓库混淆。

## 接续工作

2026-12-05 更新：已整理 [pilot-001](03_curation/pilots/pilot-001/README.md)，对三个优先问题类型各修订 10 道训练题，保留原题快照和来源组，共 18 个来源组、13 个主题簇。val/test 文件摘要未变。两份独立审核表保持空白，当前人工审核和接受数仍为 0。作者 AI 自查独立于正式账本；fiction-001 的旧 AI 预审已成为 stale。下一步由两位实际独立的人试审、协调者回收并记录分歧。

1. 先审阶段一的前三个重点入口及表格粒度。领域描述是研究假设；用户/维护者确认后可继续横向添加目录。
2. 优先筛掉共享模板过多、任务类型与素材不匹配、隐藏答案暴露或评分标准含糊的候选。当前 1200 是候选规模，不是质量承诺。
3. 两位实际独立的人填写审核记录，并对 AI 提示的问题作判断。对分歧保留裁决依据；程序不会自动抹掉反对意见。跨版本旧审核保留为 stale。
4. 用人工偏好样本校准 LLM 裁判，A/B 交换位置后再评，分领域检查不一致。现有 HelpSteer2 子集只涉及通用文字，不能替代视觉、社交或轨迹标注。
5. 实现行为环境和实际多模态产物验证，扩展长时程群聊、记忆、人格与情绪变化。之后再做主流模型基线与 PenguinHarness RSI 闭环。
6. 达到运行与证据条件后才对外发布正式 benchmark 版本、更新目标索引仓库及 RFC-0002 实验材料。

默认决策：阶段一允许单独贡献；50 题是阶段二目标；示例均不冒充真人；不将聊天中的指示当作当前用户的直接发布授权；已有方法与验收记录保留。所有仍需人工或外部证据的事项均有明确待办，未虚构完成。
