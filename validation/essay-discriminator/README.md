# 散文数据与判别器当前状态

2026-12-06。数据与实验链路已经落地；**散文判别器尚未通过有效性验收**。两个真实试运行都没有完整性与篇幅匹配的测试对，不能把缺失测试结果解释为接近真人。

[打开离线结果页](index.html) · [20 篇样本与生成要求](../../03_curation/collections/essay-next-001/index.html) · [方法与指标](../../00_methods/essay-discriminator.md)

后续的 [生成器专项实验](../essay-generator-001/README.md) 已完成：29 次调用，验证组客观达标由 5/7 增至 7/7。内容代理检查仅 1/7 通过（4 次协议失败、2 篇内容疑点），因此不能将 7 篇全部视为合格校准样本。该轮未调用来源裁判，下面两个历史试运行的测试对和分数保持不变。

| 项目 | 已完成 | 仍缺少 |
| --- | --- | --- |
| 来源数据 | 20 篇完整页面正文、7 作者组；时代/篇幅/素材与哈希齐全 | 3 篇试题命中暂缓；已收 1 人覆盖 20 篇的整体好评，逐项核验与多人盲评待补 |
| 生成实验 | 两轮 6 / 4 项任务，真实请求 18 / 10 次 | 两轮分别仅 1 篇长度合格；测试可比对均为 0 |
| 判别器 | 冻结 D_train/D_test、逐字证据与请求核验、置信区间实现、仅训练组反馈导出 | 未见生成家族、足够独立测试作者、真人对齐与有效性证据 |
| Skill | 采集审核、散文生成器与散文判别器三项，含可运行命令、版本和交接规则 | 尚未实现 PenguinHarness RSI 自动迭代 |

第一轮所有稿都进入裁判，用于发现流程缺口；第二轮增加预先声明的一次篇幅修正，并拦截不匹配配对。旧结果和代码完整保留，不混报两轮准确率，不把同一作者或重复作品计作独立增量。

现已收到 1 位评审对全部 20 篇的整体选样反馈：质量好、此前不熟悉、素材公平。这不是来源判别盲测，未补造量表分或逐篇证据。下一步核对新 AI 成稿及内容检查意见，补充另一个实际生成模型家族，再选未参与调试的新作者冻结测试。至少 50 篇/来源类别、10 个独立测试作者组、2 位独立评审等门槛见方法文档；当前代码不会自动宣称满足外部条件。

## 可执行入口

```powershell
python -m pip install -e ".[dev,curation]"
python scripts/essay_corpus.py check --cache outputs/essay-next-001
python scripts/build_essay_review.py private/essay-review-NEW.html --cache outputs/essay-next-001 --reviewer reviewer-01
python scripts/verify_essay_run.py outputs/essay-discriminator-001
python scripts/verify_essay_run.py outputs/essay-discriminator-002
python scripts/install_project_skills.py
```

安装器拒绝覆盖已有 Skill，便于保留本地修改；可用 `--only turingbench-essay-generator` 只装新增项。源码在 [.agents/skills](../../.agents/skills/)；调用名 `$turingbench-curation`、`$turingbench-essay-generator`、`$turingbench-essay-discriminator`。已安装后需要修改时，检查差异再同步，不重复安装覆盖。
