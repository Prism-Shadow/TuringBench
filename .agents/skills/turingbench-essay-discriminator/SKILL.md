---
name: turingbench-essay-discriminator
description: "运行 TuringBench 散文来源判别器：按作者隔离数据，冻结 D_train 与 D_test，调用现有模型，逐字校验破绽证据，报告准确率、骗过率、真人误判与校准门槛。用于建立裁判、验证实验或导出 RSI 训练反馈。"
---

# TuringBench 散文判别器

新增的提示词适配与独立 `discriminator` 任务见仓库 `00_methods/humantalk-audit-v4.md`，由 `scripts/essay_audit.py` 显式运行。新协议只返回来源倾向、是否认出作品和原句编号；不混入 Q 或 R/O/G 分数，不看另一裁判意见。旧 D 的冻结版本与历史实验保留。

批量预审不能用可读性或“文风整齐”当作真实来源标签。需按作者、体裁、时代与生成模型家族校准；不同 alias 不等于独立家族。认出作品、弃权、协议失败单列，真人误判率与有效覆盖率同时报告；模型自报概率不是已校准概率。真实来源依据出处和生成回执，模型判断不能反过来制作金标准。最终“真人难以区分”的主张仍须独立真人盲测。

已取得三对新作者、同条件、篇幅匹配的初步诊断样本。六篇中一次明确判断、四次弃权、一次证据格式失败，双侧内容代理通过的一对中清晰判定为 0/2。先读 [配对试验](../../../validation/essay-paired-003/README.md)。报告计划对数、篇幅匹配对数和双侧 Q 通过对数。机器有拒判时，人的阅读偏好、来源猜测、未决数和机器的强制二分成绩应各自给出分母。

使用本机 `private/essay-paired-003/index.html` 让真人先独立盲读。用 `python scripts/essay_review_desk.py score <锁定答卷>` 读出本人的配对猜测与偏好。答案键仅由协调者保管，冻结裁判的诊断只用于留存和独立审计。开展下一轮校准时增加未见生成模型家族，保留正式样本量、作者数和独立评审门槛。

定位含 `pyproject.toml` 与 `03_curation/` 的仓库，从根目录运行。先读 `00_methods/essay-discriminator.md`。当前实现为候选判别器，不因脚本运行成功就宣称分类有效。

## 冻结前

1. 运行 `python scripts/essay_corpus.py check --cache outputs/essay-next-001`。按来源作者分离 train / validation / test；同作变体跟随作者。核对双方时代、篇幅与素材，排除来源不明或明显可识别名篇。
2. 只检查显式配置的模型协议、host 和 model，不读取或输出 API 密钥。`Provider.from_env()` 支持环境变量的 Anthropic 或 OpenAI 兼容服务；缺失时先完成数据检查与离线测试，再请求缺失配置。不同 alias 不等于不同模型家族。
3. 在结果揭盲前选定样本、预算和阈值。`prepare` 同时生成不可覆盖的 `plan.json`、`D_train.json`、`D_test.json`，绑定任务、源文本、参数与代码哈希。输出含私有标签，只放 `outputs/` / `private/`。

```powershell
python scripts/essay_discriminator.py prepare outputs/essay-d-run-NEW --cache outputs/essay-next-001 --ids essay-next-gongchen-qiaobian essay-next-niaoqi-hewan essay-next-yu-liukaiqu essay-next-yu-wangyuqi essay-next-chuxia-tianye essay-next-boru-chanyi
python scripts/essay_discriminator.py run outputs/essay-d-run-NEW
python scripts/essay_discriminator.py report outputs/essay-d-run-NEW
python scripts/verify_essay_run.py outputs/essay-d-run-NEW
python scripts/export_essay_audit.py outputs/essay-d-run-NEW validation/essay-d-run-NEW
python scripts/essay_discriminator.py feedback outputs/essay-d-run-NEW outputs/essay-train-feedback-NEW.json
```

此例上限 18 次请求（6 次生成、12 次来源判断），不自动重试。先说明预算；已有用户授权则执行。中断或失败保留原目录，不能覆盖成功前的失败，也不能补跑到得分满意。

## 运行与核验

- 生成器只接收匿名的共同写作条件。判别器接收相同的共同写作条件和一篇匿名正文。作者、标签、来源网址和配对关系由协调者保管。判别时关闭浏览和执行工具。
- 按相同规则规范两类正文；保留原文和原始响应。诊断短引文必须在正文中逐字且唯一，定位以 Python 字符索引计。截断、无效 JSON、伪造引文算失败，不能算骗过。
- 认出作品单列；拒判单列。检查强制 balanced accuracy、已决准确率、AI 骗过率、真人误判率、覆盖率、质量 proxy 和每项分母。不能用 1 个评审或同作者多篇当多个独立样本。
- 查看按作者 bootstrap 区间和历史/当代分层。模型判断的质量仅是 proxy，真实质量与证据偏好需要独立真人抽检。
- 当前 runner 的跨模型家族与真人对齐门槛固定未通过；后续须设计可审计的外部审核接入，不可以手工把报告的 `calibrated` 改成 true。

## RSI 边界

篇幅或完整性不合格时，两侧一起跳过判别，并保留计划分母。若需要一次篇幅修正，必须在 `prepare` 时加入 `--length-repairs 1`，6 对样本预算上限随之变为 24 次；修正只能参考生成稿和客观字数，不能读取裁判意见。不对网络错误重试。核验脚本重建请求摘要、检查标签绑定、证据原文位置及预算。公开导出不含原文全文；完整文字复算需要本地原始记录。

参考已完成的 `validation/essay-discriminator-001/` 与 `002/`：两轮都没有可比的测试对，均未校准。不能照搬这两轮已揭盲的数据继续声称“未见测试”；先在训练/验证组解决稳定成稿，再准备新的测试作者和样本。

只把 `feedback` 导出的 **train + D_train + AI** 内容交给生成 Skill 优化。验证组只用于选版本；测试组结果或诊断不能混入训练反馈。看过测试后继续调参要换测试集和实验编号。此工具没有自动实现生成器优化或 PenguinHarness 接入；完成这些前不能报告 RSI 增益。

交付当前数据版本、冻结哈希、实际请求数、有效/失败数、可复算报告及未通过门槛。如果准确率接近随机，明确这位裁判尚不能区分这些样本，不能直接解释为生成器已达到真人水平。

## 直接表述作为候选线索

`00_methods/direct-expression-v1.md` 和 `scripts/direct_expression.py request discriminator` 提供新 D_train 候选配置。观察正文中多余的防御性措辞、自证说明、验证过程和来源清单，给出原句编号、证据方向与语境局限。只接收匿名共同写作条件和正文，不接收 Q 分数、润色历史、真实来源、作者或其他裁判意见。

真人也可能有这些表达，AI 也能没有。不能按关键词或数量映射来源概率，不以表达分代替来源判断；必要引用、人物对白与真实限定不计为自动 AI 信号。校准时纳入含有和不含这些现象的真实两类文本，按作者、体裁和模型家族分层，报告真人误判与有效覆盖率。人工或 AI 修改过的真人作品不得仍冒充未改写真人金标。新配置和开发反例不修改冻结的 D_test，也不构成新的分类准确率结论。
