# HumanTalk 提示词迁移与批量审核 v4

这是一套可运行的模型预审流程。Q v4、润色保真、可读性和来源分类分别运行；先用工程控制验证协议与语义边界，再用独立人工标注材料校准批量放行策略。旧 Q v2/v3、D 和历史分数保持原版本。

后续 Q v4.1 的素材规则、独立人工内容标注入口及验收分母见 [audit-calibration-v1.md](audit-calibration-v1.md)。005 新增 40 条单因素开发控制和 15 篇既有来源的校准包；它们不改写 004 的冻结结果。

## 来源与改动

借鉴 [HumanTalk eval/prompts](https://github.com/zjunlp/HumanTalk/tree/22e483d80bdc90c812b8f59e8f1b061782ca3d14/eval/prompts) 的单维判断、明确档位、证据定位和 R/O/G 两两比较。参考版本采用 Apache-2.0 许可。本项目重新编写适配提示词，没有把上游评测结果当成人工金标准。

| 上游文件 | 本次读取的 SHA-256 | 吸收与调整 |
| --- | --- | --- |
| judge_fidelity.md | f0d136426154d28b15eacb36ceb52d320598f3934215e16a71e6ad68a3f5660b | 数量、否定、范围、确定性、因果、对象与术语；新增覆盖检查、重要限定保留和 uncertain |
| judge_readability.md | 7f72029bacc5969dd6dda392b717a4e56df82c416248ce717063feb40f284b5f | 阅读负担 R、组织 O、衔接 G；按体裁调整，正反顺序均评，不强迫不确定项评分 |
| baseline_T.txt | b2c9d3dd40371f8152673d75b323ac154949356cd8f99e934f250047a92ecbb6 | 针对阅读障碍编辑，保留事实与结构；追加时代、状态、未知事项和文学节奏约束 |

实际提示词的唯一代码来源为 [audit_prompts.py](../src/turingbench/audit_prompts.py)，输入/输出 schema 与证据校验在 [essay_audit.py](../src/turingbench/essay_audit.py)。运行计划保存提示词全文、schema、代码、数据和请求的哈希。

## 六种独立任务

| mode | 只交给模型的内容 | 输出用途 |
| --- | --- | --- |
| brief | 原作品、提取出的事实素材、体裁 | 检查提取是否失真、关键素材缺漏及原作表达泄露。不能证明作者身份或外部史实 |
| quality | 匿名共同写作条件、待查正文、体裁 | Q v4：逐条素材覆盖、时代、视角、连贯性，以及关键断言与合理细节的区别 |
| fidelity | 同一稿件的 source 与 rewrite、体裁 | 双向检查新增与遗漏。程序根据问题严重度计算 0–4；不确定时为 null |
| readability | text_A、text_B、体裁 | 分别比较 R/O/G；程序自动生成交换 A/B 的第二次调用，报告方向一致性 |
| discriminator | 共同条件、单篇匿名正文、体裁 | 来源倾向、识别作品与弃权单列；不接收 Q 结果或配对标签，概率未经校准 |
| polish | 模型自己的原稿、体裁 | 保真润色候选。输出状态始终为 generated_pending_checks，不自动采用 |

共同写作条件不是完整原作。原创内容的正常动作、感官、修辞、背景例举可以合理补充；新增核心事件或关系须有素材支持。润色任务要求保留原稿事实，不继承原创模式的自由补充权限。来源提取可以读取真人原文，生成与润色只能使用共同条件和模型自己的稿件。

Q 的材料列表必须完整返回；missing 与 uncertain 保留区别，材料缺口用 brief_gap 路由回采集。模型只选择编号，程序从输入提取原句及字符位置。JSON 合法、证据可定位都不能证明语义判定正确。

R/O/G 只衡量表达，不衡量来源或总体文学价值；相对更好也不证明绝对达标。拒判不记作平局。不得把润色导致的事实变化用可读性优势抵消。D 认出作品不记成来源分类成功。

## 批处理输入与运行

输入 JSON 使用 `schema=essay-audit-dataset/1`、`purpose=development|calibration_pilot`、`cases`。每个 case 必须含：

```json
{
  "id": "control-001",
  "source_group": "control-topic-001",
  "split": "train",
  "task": {
    "mode": "quality",
    "genre": "散文",
    "conditions": {"materials": ["叙述者不知道来客的目的。"]},
    "text": "他还站在门外，我猜不出他来做什么。"
  },
  "expectation": {"origin": "engineering_control", "status": "pass"}
}
```

`expectation` 可为 null。这里仅支持标明来源的工程期望，不提供代填人工标注的入口。作者/来源组、期望答案、训练划分和其他裁判结果不进入模型请求。相同来源组不能跨 train/validation；开发 runner 拒绝 test。真正独立的人工金标准通过已有审核流程接收，不能把以上控制题算成人类认可的样本。

```powershell
# 当前显式环境服务上的旧 Q v3 / 新 Q v4 对照；6 条样本对应 12 次调用。
python scripts/essay_audit.py prepare validation/essay-audit-004/controls.json outputs/audit-current-NEW --variants q3 adapted --max-calls 12 --max-tokens 4096
python scripts/essay_audit.py run outputs/audit-current-NEW
python scripts/essay_audit.py report outputs/audit-current-NEW

# 独立模型配置不覆盖现有环境。示例配置只有地址、模型与密钥环境变量名。
python scripts/essay_audit.py prepare validation/essay-audit-004/controls.json outputs/audit-astra-NEW --profiles 00_methods/audit-profiles.example.json --variants q3 adapted --max-calls 12 --max-tokens 4096
python scripts/essay_audit.py run outputs/audit-astra-NEW --credential-file path/to/local-credentials.txt --credential-label codex --credential-profile packy-astra
```

凭据文件是用户显式指定的本地文件，每行形如 `codex：sk-...`。只加载选中的标签至当前进程，不复制密钥到项目、日志或持久环境。也可事先配置 `PACKYCODE_OPENAI_API_KEY` 并省略文件参数。先核对该令牌的可用模型；不会用 Claude、Gemini、DeepSeek 分组令牌冒充 GPT 调用。中转站响应中的 model 字段是服务商自报，不能证明后端模型身份。

所有输出目录必须是新的 `outputs/` 或 `private/` 子目录。`prepare` 不调用模型。`run` 在凭据齐备后开始，不重试网络/协议失败、不覆盖已开始的运行，连续三次失败停止并保留未执行分母。批量规模由显式 `--max-calls` 控制；每次输出上限 8192 token，默认 4096。输出额度包含推理时不同服务的计数规则，不能当成统一费用。

报告可离线重建：逐一核对冻结请求、回执、响应和解释结果。当前代码变动后，用运行目录内 `code/scripts/essay_audit.py report <原运行目录>` 复算。聚合报告没有作品全文，可用 `report --output validation/<新目录>/report.json` 导出；请求、原文、响应和具体诊断留在私有目录。

## 比较与自动审核门槛

首轮用相同六条既有工程控制，比较当前模型和 GPT‑6.3 Astra，各运行旧 Q v3 与新 Q v4，共最多 24 次。它们已经用于开发，只测回归和调用协议，不能再声称未见测试。按配置报告计划/实际请求、有效协议、工程标签一致数、失败及三个控制主题组。

提示词/模型对照默认关闭接口的原生 schema 约束，避免把传输机制的变化误当提示词提升。原生约束在独立的新运行中用 `--strict-json` 开启，只接受 adapted 一版且所有 profile 声明支持。无论原生约束是否开启，本地 schema 与证据校验都执行。接口版本、参数和原生约束设置分别冻结；相同请求数与输出上限不等于相同总计算量或价格。

后续校准从约 100–200 条材料开始，覆盖多作者、多体裁、多种生成模型、严重错误、合理补充及边界案例。开发材料、选版材料与最终未见材料按作者/原作分组隔离。两位真人独立标注，报告人际一致性并保留分歧；判断资料不足时不强行制造共识。

在结果揭晓前确定可接受的严重错误漏报、合理细节误报与人工复核覆盖率，估计区间并决定是否扩样。抽检必须包括模型一致通过的样本，不能只看被模型标红的疑点。第二模型独立判断时不先看第一模型结论；模型家族名称与返回的实际模型分别记录。不同别名及两票一致不证明独立或正确。

当前 runner 只记录模型预审：`human_calibrated=false`、`automatic_release_enabled=false`。扩大放行需要真实校准证据和另行冻结的路由策略；不能修改这两个字段追认通过。正式来源标签来自可追溯来源与生成回执；D 的误判、弃权、认出作品和协议失败须各报分母，不能把骗过模型解释为骗过真人。

生成流程采用“原稿 → 有上限的润色 → fidelity + Q → R/O/G 比较”。只把训练组反馈用于迭代，验证组选版本，冻结测试不回流。最终比较需保留同模型、相近成本的独立采样择优对照，单列真人盲评。

## 接口参考

- [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)：Responses 的 `text.format`，另处理拒绝与不完整结果。
- [OpenAI reasoning](https://developers.openai.com/api/docs/guides/reasoning)：显式推理 effort；不混入不兼容的 temperature 参数。
- [Claude Structured Outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)：Messages 的 `output_config.format`。本轮仅提供适配与离线协议测试，未据此宣称已实测 Claude。
- [PackyAPI Codex 配置](https://docs.packyapi.com/docs/cli/3-codex.html)：核对的接口为 `https://cf.api.fan/v1`，使用具备目标模型权限的令牌。
