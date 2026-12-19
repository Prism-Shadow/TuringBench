# 五位新作者的散文扩充候选

本批按原作反推共同写作条件，增加五个与先前记录不重叠的作者组。已收到一位评审覆盖五篇的来源审核及同一人的后续条件复核：三篇维持现有条件，黑陶篇和王安忆篇的修订条件均已认可，并完成两家模型重新生成。仍为开发样本，不属于新的冻结考试集。

当前进度见 [五篇状态页](../../../validation/essay-paired-004/status.html)。[原始选项汇总](../../../validation/essay-paired-004/human-review-001.json)、[两篇复核结果](../../../validation/essay-paired-004/human-review-002.json) 与 [王安忆篇确认](../../../validation/essay-paired-004/human-review-003.json) 分开保留实际选择。黑陶篇采用 [conditions-002](revisions/conditions-002.json)，王安忆篇采用 [conditions-003](revisions/conditions-003.json)，保留全文并把明确情绪补回素材第1、2条。原始 `catalog.json`、旧条件草案和旧实验保持冻结时的内容；当前生效版本见 [current-set-001](../../../validation/essay-paired-004/current-set-001.json)。

| 作者 | 作品与范围 | 取样形态 |
| --- | --- | --- |
| 张炜 | 《松浦居随笔·遗弃与忠诚》 | 独立小节全文 |
| 王安忆 | 《南陌复东阡》 | 正文全文，去网页导语 |
| 周晓枫 | 《安静的风暴·温度》 | 独立小节全文 |
| 乔叶 | 《果酱与面包片》最后三段 | 创作谈片段，需审承接边界 |
| 黑陶 | 《在江南凝视·过大庾岭》首日行程 | 连续纪行片段，第二日未纳入 |

在 [审核网页](../../../validation/essay-paired-004/index.html) 查看出处、共同写作条件、素材依据和当前批次状态。网页本身可离线使用，打开原作链接需要联网。

- [sources.json](sources.json) 是人工审核前的助手采集与素材提取记录，未冒充人工审核。
- [catalog.json](catalog.json) 给出正文范围、快照与正文哈希、实测篇幅、素材段落依据和匿名共同写作条件。
- [controls.json](controls.json) 是 6 对共 12 条开发对照句，预期标签由助手设置。它们不代表新的人工金标准。
- [human-followup.json](human-followup.json) 记录上一批真实审核意见如何进入开发；有分歧的意见继续保留分歧。
- 逐题生成提示词放在 `02_questions/writing/personal-essay/public/essay-004-*/prompt.md`。

本批优先选取 2022 年以前具名发表的作品。可靠出版来源支持人类来源的可信度，不证明每段私人记忆都是独立核实的史实。没有在一次搜索中找到试题，也不等于作品未进入模型训练或评审没读过。

筛选过程中，张炜《消逝的灯火》出现直接阅读试题线索，阿来《声音》出现教辅目录线索，因此没有进入本批。后者线索未充分核实，保留为候补。原始快照与检索工作记录在本机 `outputs/essay-candidates-004/`，不上传真人全文。

## 审核操作

1. 用评审自己的代号填写，逐篇打开原作链接，按照网页标明的正文范围阅读。
2. 填写作品质量、熟悉度、共同写作条件公平性、节选范围四项。认识作者不等于读过这篇作品。
3. 不确定可以选择“无法确定”。需要补充素材时，写缺少的事实及原文位置；不必替模型重写文章。
4. 五篇完成后导出 JSON。页面不会自动上传，草稿也不算最终提交。

看过出处的采集审核者不得在同一批来源盲评中计为未暴露评审。之后的盲评包将独立编排；本页没有提供其答案。

## 重建

```powershell
python scripts/run_essay_expansion.py build --cache outputs/essay-candidates-004
python scripts/run_essay_expansion.py review
python scripts/run_essay_expansion.py validate-review --review <下载的最终审核JSON>
```

生成批次已经冻结后，不覆盖条件、快照、历史调用或旧结果。收到条件修订，先建立新的条件版本，再重新生成受影响作品。
