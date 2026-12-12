# 散文生成器 001：有上限的局部修订

2026-12-06。**验证组客观达标由 5/7 增至 7/7；内容代理检查仅 1/7 通过。** 完成了生成工作流的工程验证，还不能将这批稿件全部视为合格的判别器训练样本。

[打开公开结果页](index.html) · [生成方法](../../00_methods/essay-generator.md) · [生成器 Skill](../../.agents/skills/turingbench-essay-generator/SKILL.md)

| 阶段 | 作品运行数 | 初稿客观达标 | 末稿客观达标 | 内容代理检查通过 | 实际调用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 v1 | 3 | 1/3 | 2/3 | 0/3 | 9 |
| 训练 v2，同一失败作品复测 | 1 | 1/1 | 1/1 | 1/1 | 2 |
| 冻结 v2 验证 | 7 | 5/7 | 7/7 | 1/7 | 18 |

合计 **29 次请求、10 篇不同作品、11 次作品运行**。保留全部初稿、采用及拒绝的修订、错误与回执。训练复测不算新增独立样本，旧结果不按新协议追认。客观达标只含正常结束、基本正文格式、冻结的 ±10% 字数区间；不代表素材正确或像真人。

本轮最大总预算预先声明为 50 次。训练 v1 用了 9 次后结束，单篇复测用了 2 次后结束，再开放验证最多 35 次，因此进入验证时最坏累计为 46 次。没有重用已结束运行的闲置额度。

## 冻结验证时的 6 个未通过项

| 作品 ID | 状态 | 排查结论 |
| --- | --- | --- |
| essay-next-niaoqi-hewan | 检查协议失败 | 检查器的一条 65 字引文不在生成正文中 |
| essay-next-yu-wangyuqi | 检查协议失败 | 检查器的一条 32 字引文不在生成正文中 |
| essay-next-yu-wushan | 检查协议失败 | 引文存在，但一条仅 6 字，低于冻结的 8 字门槛 |
| essay-next-yu-xuye | 检查协议失败 | 引文存在，但一条仅 7 字，低于冻结的 8 字门槛 |
| essay-next-yu-hongxuefan | 检查响应有效，有内容疑点 | 标记原条件未提供的死亡、书局关闭事件；待人工确认 |
| essay-next-yu-zengmengpu | 检查响应有效，有内容疑点 | 将补充具体法国作家姓名视为新增关键事实；可能涉及合理补充的边界，待人工判断 |

另一篇 `essay-next-yu-liukaiqu` 通过全部内容代理项目。**4 次协议失败表示检查结果不可接受，不表示 4 篇文章质量差；其余 2 篇也只是模型提出的疑点。** 当前不能计算真人质量合格率。先人工核对这些内容疑点与共同条件；新一版检查协议应使用训练材料或独立校准材料，原验证分数保持不变。

## 后续人工裁定（不重算冻结分数）

已收到同一位评审对三条具体疑点的明确反馈：**洪雪帆死亡事件、现代书局关闭事件均属于偏离素材编造；补充雨果、乔治·桑、缪塞姓名属于合理细节，检查器对此误报。** 第三项以新记录追加，前两项与原话回执保留。匿名判断绑定本次运行、末稿和诊断哈希，见 [人工裁定记录](../../03_curation/collections/essay-next-001/generated-content-reviews/README.md)。

这两篇稿件的三条内容疑点均已裁定，但其余四篇的检查协议失败仍待处理。本次不认定整篇通过，不增加独立评审人数，也不把 1/7 改为 2/7。新记录作为后续校准线索；若据此调整检查器，新版本须换独立材料验证。

## 本地查阅与复算

含全部三项人工裁定的本地全文页面在 `private/essay-generator-001/reading-reviewed-002.html`；原查阅快照 `reading.html` 和 `reading-reviewed-001.html` 保留。页面显示出处，供协调者核对质量，**不是独立盲测**。无需重复审核已经确认过的 20 篇真人作品；此处要审的是新 AI 成稿及内容检查意见。文件中内嵌全文，双击即可打开，无需服务。公开仓库只保存摘要与代码快照。

```powershell
python scripts/verify_essay_generator.py verify outputs/essay-generator-001-train --code-root validation/essay-generator-001/train-v1/code
python scripts/verify_essay_generator.py verify outputs/essay-generator-002-train --code-root validation/essay-generator-001/train-v2/code
python scripts/verify_essay_generator.py verify outputs/essay-generator-001-validation --code-root validation/essay-generator-001/validation-v2/code
python scripts/build_generator_reader.py --runs outputs/essay-generator-001-train outputs/essay-generator-002-train outputs/essay-generator-001-validation --output private/essay-generator-001/reading-NEW.html
python scripts/build_generator_reader.py --public --runs validation/essay-generator-001/train-v1 validation/essay-generator-001/train-v2 validation/essay-generator-001/validation-v2 --output validation/essay-generator-001/index.html
```

每个子目录包含冻结计划、报告、审计摘要、逐篇指标及代码快照。独立核验器使用原始私有记录重建提示词、段落替换、采用决定及统计；公开摘要本身不足以复算未公开全文。源码哈希和回执绑定提高可追溯性，不是服务商对作者来源或语义正确性的证明。

## 结论的范围

- 三个阶段均使用同一 DeepSeek 服务；模型别名可能随服务更新，回执记录请求与响应模型。没有跨模型家族证据，内容代理也不是独立真人裁判。
- 验证 7 篇只来自 2 个作者组，且部分参加过旧开发试跑。预设 90% 门槛仅用于这一小规模工程检查，不等于对全新作品的泛化结论。
- 未用 test 作品生成或调参、未调用 D_train/D_test、未使用真人正文改写，也未执行 PenguinHarness RSI。旧判别器的可比测试对仍为 0。
- 下一阶段依次补足内容质量核验、不同生成家族的基线、未见作者上的裁判校准；通过后再用 D_train 反馈优化生成策略，并由冻结 D_test 验收。

## 已完成检查

131 项自动化测试通过，含段落替换、原文隔离、调用预算、失败保留、证据定位及篡改检测，记录见 [pytest.xml](pytest.xml)。三个阶段均用冻结代码重放核验通过；20 篇来源快照、24 个领域 / 1200 道候选的结构检查通过。公开与私有 HTML 已在本机 Chrome 的离线桌面、手机尺寸下验证筛选、搜索与展开，未出现脚本错误或网络依赖，记录见 [reader-check.json](reader-check.json)。这些检查不替代真人内容评价。
