---
name: turingbench-essay-generator
description: "在 TuringBench 的训练与验证材料上生成散文，用实测字数驱动有上限的局部修订，核对素材与时代并保留可复算记录。用于建立稳定生成基线；不使用考试裁判反馈或真人原文改写。"
---

# TuringBench 散文生成器

使用会话中已知的 TuringBench checkout；核对 `pyproject.toml` 和 `03_curation/`，从根目录运行。先读 `00_methods/essay-generator.md`，查看已有运行及预算。执行既有授权范围内的开发实验，保留失败与旧版本。

## 生成与修订

- 只用 train / validation 中可试生成的材料。时代、素材和字数范围由数据版本提供，不为了提高通过率改门槛，不读取 test 内容或 D_test 诊断。
- 先按原条件独立成稿。编辑必须收到明确的待替换原文及分开的前后文，不能仅让模型数段落编号。由程序计算需要的片段字数、执行替换、确认未选文字未变，再决定是否采用。
- 原稿、所有响应、被拒修订和实际调用数全部记录。程序不截字、不复制填充，也不允许助手手写正文来冒充被测模型输出。停止条件由冻结计划决定。
- 真人正文单独放在私有 reference 文件，不传给生成或内容检查模型。内容检查只审素材覆盖、时代、视角、连贯性；引文逐字核验，重复引文列出全部匹配位置。它是质量代理，不能算人类偏好或来源判别准确率。

```powershell
python scripts/essay_corpus.py check --cache outputs/essay-next-001
python scripts/essay_generator.py prepare outputs/generator-train-NEW --cache outputs/essay-next-001 --split train
python scripts/essay_generator.py run outputs/generator-train-NEW
python scripts/verify_essay_generator.py verify outputs/generator-train-NEW
python scripts/verify_essay_generator.py export outputs/generator-train-NEW validation/generator-train-NEW
```

每篇最多 5 次请求：初稿 1 次、局部修订至多 3 次、合格后内容检查 1 次。先说明总预算再执行；网络失败不自动重试。修改策略只依据训练证据，验证组使用冻结版本。随后把命令中的 `--split train` 换为 `--split validation`，使用新的输出目录。现有数据是开发集，部分作品曾试跑，不能冒充全新最终测试。

## 核验与交接

在盲评迭代中保留共同写作条件、初稿和局部替换稿。改写前后对照人物、数量、否定、时间先后与未知事项。写得更顺却把传闻写实、把未知动机断言成交易，都属于语义改变。使用新的训练反馈时，另设同模型、同素材、同调用或 token 预算的独立多次采样择优组。按预先选定的质量门槛及独立盲评比较两组，记录失败尝试和全部成本。[三组配对及后续对照](../../../validation/essay-paired-003/README.md)

核验器重建每次提示词、编辑和质量检查；检查正文、角色、回执及预算。导出器保存公开元数据和代码快照，全文与诊断引文留在忽略目录。旧版本复算可加 `--code-root validation/某运行/code`，该目录必须是本项目记录的代码快照。

用 `python scripts/build_generator_reader.py --runs outputs/某次已完成运行 --output private/generator-reading-NEW.html` 生成全文查阅页，显示来源、共同要求、初稿、末稿与检查意见。它用于质量核对，不是独立盲测；检查协议失败与文章内容缺陷必须分开解释。

报告初稿与末稿的客观达标数、内容代理检查、每个失败原因、作者组与请求数。分开列出训练复测和验证结果，不把同一作品的多次尝试算多篇。只有后续独立盲评证明自然度提升、质量不退化，才讨论拟人度或 RSI 增益。

用户对某条内容疑点的裁定，单独记录在集合的 `generated-content-reviews/`，绑定冻结计划、末稿和具体诊断，原话回执私有保存。只记录明确说出的条目，不代判遗漏项，不自动升级整篇通过或重算旧分数；同一评审保持同一代号。这类意见若用于改进检查器，应另备未参与校准的材料验证新版本。记录格式与边界见该目录的 README。

## 已确认条件的重生成

`scripts/run_approved_regeneration.py` 接收新输出路径、修订方案、实际确认记录与显式调用上限。只有真实答卷中无附带修改备注的认可才可进入生成。每个来源两家模型各一份初稿、最多各两次局部篇幅修订、各一次 Q，上限为每个来源 8 次；此前的失败与旧稿不覆盖。原先黑陶篇的 `run_essay_revision.py` 是历史入口，保持冻结代码。

使用 `report` 从回执重建提示词、局部替换及 Q 解析结果；主代码变化后，用运行内归档脚本并显式传 `--root <仓库路径>`。模型正文、服务回执和凭据留在本机，公开元数据与用量。五篇当前版本汇总在 `validation/essay-paired-004/current-set-001.json`，四份重生成稿件对应两篇原有来源，不增加独立作者数。

## 按实际原句判断做局部修订

004 的五处实际判断及九次调用结果见 `validation/essay-paired-004/repair-001/README.md`。从真实答卷选择素材偏离与表达生硬项；合理细节单列保护。`run_essay_repair.py` 冻结三份稿件的四处替换范围，原生成模型只输出替换片段，另一模型家族核对含义，再跑原 Q；每份三次，上限九次，无重试。程序确认其余文字逐字不变，所有候选和回执保留。

修复人物关系时先明确谁是谁的同学、谁是谁的姐姐，不把「姐姐的同学」改成「同学的姐姐」。机器一致通过仍可能错；本轮该关系改稿暂不采用。表述流畅或局部检查通过都不自动替换基准稿，不以助手观察代替新增真人验收。编辑失败可成为开发反例，不能循环改到通过后只报告最后一次。
