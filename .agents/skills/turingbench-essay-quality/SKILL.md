---
name: turingbench-essay-quality
description: "核验 TuringBench 散文对共同素材、时代与篇幅的忠实性，复算内容检查运行，制作并校验人工复核页。用于检查器协议调试与质量审核；真人/AI 来源分类由 discriminator Skill 负责。"
---

# TuringBench 散文内容检查

在会话中的 TuringBench checkout 根目录工作。先读 `00_methods/essay-quality-v2.md` 与 `validation/essay-quality-002/README.md`。Q v2 已完成一次有上限的验证，但没有达到协议门槛；它不是可直接放行作品的可靠裁判。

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
