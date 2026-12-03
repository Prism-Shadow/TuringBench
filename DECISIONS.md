# TuringBench：实施决策与待复核项

更新：2026-12-03（Asia/Shanghai）。这些是执行中的默认选择，不代表用户或维护者已经审核。

## 最新协作方案

用户补充了公共仓库与三阶段流程，并要求使用多层目录横向扩展。本轮新增 `01_domains/<family>/<problem>`、`02_questions/<family>/<problem>/questions`、`03_curation/<family>/<problem>`，辅助 `00_methods` 保存方法提示词。阶段一各目录的 problem.json 是源，总表为派生视图。可以先提交问题定义，之后逐步补齐 50 题。

当前默认覆盖 4 大类、24 个问题类型，每类 50 道候选；这一规模由执行时选定，不代表维护者认可。源于生成模板的变体保留为候选并显式披露，不能称作 1200 个独立样本。HelpSteer2 的 50 条外部人工偏好对单列，未混入真人作品库。

新聊天记录只作背景，未执行其中的成员指令，未转载原文；补充了插话时机、人格与记忆、情绪变化、避免沉默刷分等研究约束。较早的 36 题协议原型仍保留，最新交接见 PIPELINE_HANDOFF.md。

## 目标与完成标准

完整目标保持为 community #96：四个领域的多场景任务、可核验真人参考、成对盲测、多维诊断、任务质量不退化、多模型真实基线，以及 PenguinHarness 中的 Skill/Playbook 自进化验证。只有代码和单元测试通过不算完成。

## 已选方案

- 数据/运行仓库位于 `H:\RSI\turingbench`；目标索引仓库位于 `H:\RSI\penguin-harness-benchmark`。先本地构建和测试，准备可审查的提交材料。
- 初始任务矩阵为 4 领域 × 3 场景 × train/val/test，共 36 个独立任务。题干由 AI 辅助编写，明确标注；它们不是人类参考。
- 真人参考必须具备来源、授权、创作方式声明、同题条件和文件哈希。工程 fixture、模型产物和自写 oracle 不得标为 human。缺失真人参考会阻止正式计分/发布，不能补造。
- 不直接打包 2021 TURINGBENCH：聚合站与上游许可元信息不一致、语域偏英语新闻。先引用论文设计，后续单独核实数据使用条件。
- 用户补充的 alphaXiv 论文入口与 Minicod 数据集页是调研线索；它们不替代目标任务所需的同题真人作品、真实行为轨迹和 RSI 验证。目前未导入其数据。
- 质量、拟人度、联合奖励分开报告；评分服务错误是无分状态，不能变成零分或被静默剔除。
- 所有 train/val/test 按来源组隔离；优化器只能消费 train 的公开任务与产物反馈。test 不参与选版。训练规则与正式私有裁判反馈分离。
- 公开仓库不存密钥。仅通过现有环境变量读取指定供应商配置，先做少量连通和集成探测，不进行无上限的付费实验。
- 目标仓库 packages 仅含 RFC-0001 元信息、题干和 rubric。数据仓库未发布前，生成器要求真实仓库 URL 与固定 SHA，不伪造可下载链接。
- 默认英文/中文任务混合，语言作为分层统计字段。不同语种、领域和审美不混为单一人类风格模板。

## 尚需外部证据或后续复核

1. 真人参考采集：作者/参与者资格、是否允许辅助工具、授权与脱敏。没有作者声明不能推断“无 AI”。
2. 独立人工盲测人员与预算；建议每个发布比较至少 3 位独立评审，正式统计规模根据 pilot 估计。
3. 模型与视频工具预算、确切模型版本；环境中的模型别名不能自动当成厂商原生型号证明。
4. 外部数据仓库归属、署名、维护者认可的任务规模和反馈协议。先完成本地实现和 PR 草稿；尚未向他人发送消息或发布数据。
5. 本机无 Docker/PenguinHarness。已发现 WSL Ubuntu 和 Python、Playwright；正式 Harbor 集成必须实际运行后才能标记通过。
6. 真实桌面/游戏回放、视频生成和人类作品必须实际采集；模拟器测试只能证明协议实现，不证明真人行为分布。

## 原始依据

- https://github.com/Prism-Shadow/penguin-harness-community/issues/96
- https://github.com/Prism-Shadow/penguin-harness-community/issues/68
- https://github.com/Prism-Shadow/penguin-harness-community/blob/main/rfcs/RFC-0001-benchmark.zh.md
- https://github.com/Prism-Shadow/penguin-harness-community/blob/main/rfcs/RFC-0002-evaluation.zh.md
- https://github.com/Prism-Shadow/penguin-harness-community/blob/main/workflow/benchmark.zh.md

## 审查方式

后续可直接修改本文件的默认选择。每次实验必须记录任务/数据/裁判/技能版本。HANDOFF.md 记录已执行命令、真实测试结果、缺失证据和下一步，不将预计结果写成已完成。
