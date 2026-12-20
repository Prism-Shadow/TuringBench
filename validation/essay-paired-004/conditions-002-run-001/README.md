# 黑陶篇：已认可条件的重新生成

同一位来源评审明确认可 conditions-002 中黑陶篇的共同写作条件及正文范围；王安忆篇要求进一步修改。本运行只包含前者，保留原始五篇来源的十份稿件、旧条件与旧分数，不把一篇作品的多次生成计成新来源。

计划 `c6ac85899ac743394a63c89d9870d62815ea29f7c8acecd3bc6e1657cbdd5d2d` 在调用前冻结：DeepSeek Pro 与中转站报告的 Claude Sonnet 5.5 各一份初稿，最多各两次局部篇幅修订，再各一次 Q；上限 8 次，实际 6 次，无重试。所有初稿、被采用或拒绝的修订和回执在本机 `outputs/essay-paired-004-conditions-002-run-001/`。

| 模型 | 初稿字数 | 修订次数 | 末稿字数 | 机器内容检查 |
| --- | ---: | ---: | ---: | --- |
| DeepSeek Pro | 1005 | 1 | 1199 | 有效、通过 |
| Claude Sonnet 5.5 | 1019 | 1 | 1223 | 有效、通过 |

共同字数范围为 1120–1368，忽略标点与空白。Claude 两次 CLI 的官方标价估计合计 0.0294085 美元，不是中转站实际账单；DeepSeek 与 CLI 原始用量分别保留在报告中。API 和 CLI 温度参数不完全一致，不做严格模型排名。

Q 沿用历史 `Q-v3-expansion-004`，用于记录素材疑点，未升级成可靠的自动放行器。助手另发现一个可能的新增时间细节，以及两处复述任务说明的表达问题；这些是开发观察，没有代填真人标签，也未覆盖机器原分数。新稿的人工内容审核仍未完成。

```powershell
# 先接收实际下载的条件复核；重复同一文件不增加人数。
python scripts/receive_expansion_review.py receive-revision <实际复核JSON>

# 仅首次执行。已完成运行不可重试或覆盖。
python scripts/run_essay_revision.py freeze --executable <官方Claude可执行文件>
python scripts/run_essay_revision.py generate --executable <官方Claude可执行文件> --credential-file <用户授权的凭据文件>
python scripts/run_essay_revision.py quality

# 下面只读本机回执，复算提示词、局部替换、判断结果及调用上限，不再调用模型。
python scripts/run_essay_revision.py report
python scripts/build_revision_reader.py
```

真人原文、模型全文、原始审核代号与备注、密钥均不发布。公开报告含版本、摘要、字数、调用数和待核项数量。本轮没有调用来源分类器，也不构成新的来源盲测或 RSI 改进证据。
