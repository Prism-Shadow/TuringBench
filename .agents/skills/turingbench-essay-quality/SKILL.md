---
name: turingbench-essay-quality
description: "核验 TuringBench 散文是否符合共同写作条件，逐条核对素材，复算内容检查运行，制作并校验人工复核页。用于检查器协议调试与质量审核。真人/AI 来源分类由 discriminator Skill 负责。"
---

# TuringBench 散文内容检查

当前版本先读 [Q v3 配对实测](../../../validation/essay-paired-003/README.md)。运行 `python scripts/report_essay_paired.py --compare validation/essay-paired-003/report.json` 可离线核对原始记录。11/11 篇旧长稿返回有效证据；六个新语义控制只答对一个，四个协议失败。这个版本适合给人定位疑点，真实作品放行仍需要独立判断。

每条素材只返回一个主要证据句编号，其他维度单列。对新增状态变化、否定、推测和类举核对整篇上下文；额外检查“仍未知”被写成“已经证实”的情形。某个句子判定正确，须同时核对位置与实际断言。“补充的细节可接受”与“素材明确给出”保留不同标签。对配对的两侧采用相同规则，真人作品也被报错时，先让评审分辨题目漏写事实、合理细节和文本偏离。

在会话中的 TuringBench checkout 根目录工作。复核历史 Q v2 时参见 `00_methods/essay-quality-v2.md` 与 `validation/essay-quality-002/README.md`。

## 复算与审核

已有原始记录时优先离线复算，不为查状态重新调用模型：

```powershell
python scripts/verify_essay_quality.py verify outputs/essay-quality-002 --code-root validation/essay-quality-002/code
python scripts/build_quality_review.py build outputs/essay-quality-002 private/quality-review-NEW.html
python scripts/build_quality_review.py validate path/to/human-review.json --bundle private/quality-review-NEW.bundle.json
```

查阅页为非盲内容审核，允许只导出已答部分。未答项留空；导出不会自动提交或使整批通过。用户只对具体疑点表态时，只记录这些疑点，保留同一评审代号，不改写旧运行分数。原始真人全文和模型响应留在忽略目录；公开来源卡、匿名素材、哈希、参数、失败计数与复算结果。

## 修改检查器

- 核心事件、人物关系、确切年代和数量发生变化，需要素材支持。正常动作、感官和背景举例不因“材料未逐字写出”就判错；重要疑点保留不确定。私人叙述设定不等于已独立核实的史实。
- 模型选择编号，程序从真实正文提取证据。协议不通过、内容有缺陷、生成未达篇幅分别报告；不能互相替代。
- 当前脚本是固定 7 个回归、12 个控制、4 个新任务的历史实验合同，最多 27 次调用，不是通用采样器。不要在原输出目录续跑、选择性重跑或放宽门槛回填分数。下一个版本应新建合同、冻结程序和输入再验证。
- 验证结果若用于修复，该组以后只算开发/回归；另留未参与修复的材料。冻结的 D_test 与最终测试反馈不参与内容检查器开发。
- 保留全部失败和回执，按预定预算停止；网络或协议失败不能隐式重试。已获会话授权的工作无需再次询问许可。

本轮的简单控制样例为助手编写标签，只测四类明确边界；不称为真人金标准，不用其一致率声称跨作者准确率。新稿没有人工质量结论时不计算“真实准确率”，也不将 Q 的通过率解释成人机判别、拟人度或 RSI 增益。

## 具名来源审核后的语义边界

遵循 `00_methods/essay-sampling-v2.md` 中素材、情绪与情感、写作要求的区分。素材可以包含与经历有关的明确情绪要求；检查含义和表达，不强制复述情绪名称，不将主观感受当作待考证的史实。“不要扩写”一类写作要求不是正文必须复述的事实。

判断拟人化、比喻和借物抒情时，结合上下文识别其表达功能。不能仅因出现心理词、物象变化或情绪判断，就报新增关键事实；也不能因文章是抒情散文而放过明确经历、人物关系、数字与否定的改动。歧义保留 uncertain 或回到素材核对。

整篇“质量好”的人审意见不是所有句子的事实金标，也不是判别器来源标签。新条件尚未复核时，不能把旧作品在新条件下的分数覆盖旧实验。
