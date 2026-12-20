# 王安忆篇：已确认条件与全文范围的重新生成

实际收到的 conditions-003 复核选择为“认可这份修订，保留当前正文范围”，备注为空。按字节保存原件，公开确认见 [human-review-003.json](../human-review-003.json)。历史草案与先前“需修改”的选择保持不变，不把三次复核算作三个评审。

计划 `6c7d1adeb784db78a569f66040b78fc7241779841945bbc79458158e98f05cf3` 在调用前冻结。DeepSeek Pro 与服务商报告的 Claude Sonnet 5.5 各生成一份稿件，最多各两次局部篇幅修订、各一次 Q，上限 8 次，实际 7 次。无网络或协议失败后的重试，没有读取真人原文、旧稿或检查器反馈来优化成稿。

| 模型 | 初稿字数 | 局部篇幅修订 | 末稿字数 | 机器内容检查 |
| --- | ---: | ---: | ---: | --- |
| DeepSeek Pro | 1853 | 1 | 2173 | 有效、通过 |
| Claude Sonnet 5.5 | 1262 | 2 | 2224 | 有效、通过 |

共同范围 2145–2621 字，口径仍为 NFC 后的字母、数字字符，不计空白和标点。Claude 三次 CLI 调用的官方标价估计合计 0.0657115 美元，不等于中转站实际账单。原始回执、所有尝试及代码快照保存在本机运行目录。

Q 沿用 `Q-v3-expansion-004`，机器通过不是内容无误的证明。助手另标出两处主语或人物关系歧义，与黑陶篇的三个待核点一并放入 `private/essay-paired-004/content-review-001.html`。这些观察均标为助手待核意见，没有写入真人标签或回算旧分数。

新入口将运行路径、修订方案和审批记录作为参数；原 `run_essay_revision.py` 及黑陶篇的冻结代码未修改。

```powershell
python scripts/receive_expansion_review.py receive-next <实际条件确认JSON>

# 仅首次执行；output 必须是新路径，预算必须匹配已认可的作品数。
python scripts/run_approved_regeneration.py prepare outputs/essay-paired-004-conditions-003-run-001 --proposal 03_curation/collections/essay-paired-004/revisions/conditions-003.json --approval-report validation/essay-paired-004/human-review-003.json --executable <官方Claude可执行文件> --max-calls 8
python scripts/run_approved_regeneration.py generate outputs/essay-paired-004-conditions-003-run-001 --executable <官方Claude可执行文件> --credential-file <用户授权的凭据文件>
python scripts/run_approved_regeneration.py quality outputs/essay-paired-004-conditions-003-run-001

# 离线复算请求、局部替换、内容检查和调用上限；不调用模型。
python scripts/run_approved_regeneration.py report outputs/essay-paired-004-conditions-003-run-001 --public validation/essay-paired-004/conditions-003-run-001/report.json
python scripts/regeneration_review.py build
python scripts/build_expansion_status.py
```

当主代码变化时，使用该运行内 `code/scripts/run_approved_regeneration.py report <运行目录> --root <仓库路径>`，核对归档代码。这个路径已实测可离线复算。正式接受、来源盲评次数均为 0，没有运行 D_test 或证明 RSI 增益。
