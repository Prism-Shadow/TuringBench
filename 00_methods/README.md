# 阶段零：方法与提示词

这一辅助目录保存可复查的方法，实际数据仍按三个阶段组织。所有生成器和裁判版本都应随 Git 提交保存；不要把未核验的聊天经验写成基线结论。

- [direct-expression-v1.md](direct-expression-v1.md)：直接表述的四类诊断、Q/D 候选配置、采集与生成润色规则，以及保留必要限定和引用的开发对照。
- `domain-discovery.md`：生成阶段一问题定义的提示词。
- `question-authoring.md`：候选题的编写与迁移要求。
- `curation.md`：人机审核约定。实际 AI 预审消息由 `src/turingbench/pipeline.py:ai_review` 构造，原始调用回执保存在 validation。
- [humantalk-audit-v4.md](humantalk-audit-v4.md)：HumanTalk 提示词适配、Q v4、素材提取核对、润色保真、R/O/G 与独立 D；包含显式模型配置、冻结批处理及校准门槛。
- [audit-calibration-v1.md](audit-calibration-v1.md)：Q v4.1 素材使用规则、单因素对照、双人独立内容标注与第三人裁决，以及可靠替代人工的验证门槛。
- [essay-sampling-v2.md](essay-sampling-v2.md)：后续散文避开高辨识度名篇，统一双方的时代背景、篇幅口径及素材要求。
- [essay-discriminator.md](essay-discriminator.md)：匿名输入、冻结 D_train / D_test、逐字证据核验、分母与校准门槛。
- [essay-generator.md](essay-generator.md)：匿名条件成稿、实测字数驱动的有限局部修订与内容检查。对应 [生成器 Skill](../.agents/skills/turingbench-essay-generator/SKILL.md) 与 [真实试运行](../validation/essay-generator-001/README.md)。
- [essay-quality-v2.md](essay-quality-v2.md)：句子编号证据、关键事实与合理补充边界、回归/控制/新材料的冻结合同。对应 [内容检查 Skill](../.agents/skills/turingbench-essay-quality/SKILL.md) 与 [未通过门槛的验证报告](../validation/essay-quality-002/README.md)。
- [散文采集与审核 Skill](../.agents/skills/turingbench-curation/SKILL.md)、[散文判别器 Skill](../.agents/skills/turingbench-essay-discriminator/SKILL.md)：可执行命令、审核交接与实验边界。

聊天记录只用于理解研究范围，没有作为公开题目或真人基准导入。对具体模型的个人观察、私有数据提议和聊天中报告的分数都没有当作已复现实验。
