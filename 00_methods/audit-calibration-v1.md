# 从模型预审到可验证的人工替代

当前目标是验证中文散文内容检查 Q 能否在固定范围内减少人工逐篇审核，并保留严重错误的可接受上限。采集来源真伪、D 来源分类、拟人度、文学偏好和其他模态分别验证。润色保真有工程对照与同一人工入口，但还没有本批真实的改稿配对校准数据。

## 与最新人工反馈对齐

2026-12-14 核对[五篇来源审核记录](../validation/essay-paired-004/README.md)及原件后，确定本轮人工校准规则。

- 已确认的三篇原条件、黑陶篇 conditions-002、王安忆篇 conditions-003 直接复用，不要求再次审核来源或改写已确认条件。
- 素材可以包含明确的情绪。通过场景或动作含蓄表达其含义即可，不强制重复情绪词。
- 拟人化与抒情意象需要结合上下文判断；不能一律判为捏造，也不能因此免检明确事件与人物关系。
- 将“开会募捐”写成“下个月动工”、将转述写成亲见、正文复述写作指令，分别作为独立待测边界。助手观察不自动升级成人工事实标签。
- 一个人认可五篇来源并连续复核两篇条件，仍是一个来源评审；不是新增独立内容金标准，也不是盲测 D 的成绩。

[五处原句的定点复核](../validation/essay-paired-004/content-human-001.json)单独作为开发反馈。本轮两位评审独立阅读完整稿件，提交前不查看机器诊断。两类反馈分开统计，已认可的共同写作条件直接复用。

## Q v4.1 的素材使用规则

已有字符串素材列表继续表示必须覆盖。新任务可显式增加 `conditions.material_rules`，每条 M 编号恰好一条规则：

```json
[
  {"id":"M1","role":"fact","required":true},
  {"id":"M2","role":"emotion","required":true},
  {"id":"M3","role":"background","required":false},
  {"id":"M4","role":"unknown","required":true}
]
```

role 表达已知信息、情绪、背景或未知事项；required 表达是否必须体现，两者分开。可选背景没写仍记录 missing/partial，但不因此判内容缺陷；一旦写错、违反未知边界仍可判错。写作要求放在 instruction/material_scope，不混入必须复述的事实。素材拆分或规则改变需要新条件版本，不能对旧稿悄悄更换口径。历史 Q3 拒绝带新规则的输入；旧运行用自身代码快照复算。

## 本轮可直接使用的材料

[005 记录](../validation/essay-audit-calibration-005/README.md) 包含 40 条助手开发题：32 条 Q、8 条保真，共 10 个主题组。每个基础稿配三项单独替换，包含完整覆盖的正例、合理细节、情绪改写及实质错误；单因素清单逐项记录替换前后。它们只验证工程与语义边界，不是人工金标。

`private/essay-audit-calibration-005` 保存 15 篇真实校准材料：5 篇既有原作、对应的 10 篇模型稿。每篇使用同一版本已确认的条件。全体作为开发数据，按 5 个作者组计数。两份随机顺序的审核页隐藏作者、来源类别、模型名、旧 Q 结果及预期标签，只展示共同写作条件、素材、原句。

## 独立审核和登记

1. 将 reviewer-a.html、reviewer-b.html 分别交给两位不同的人。两人提交前独立填写，不查看机器诊断或讨论答案；网页不预填答案，允许分批导出。
2. 每篇核对素材覆盖、事实与认知边界、表达与写作要求，记录问题程度。有问题或不确定时给出 M/S 编号与简短说明；缺失素材允许只有 M 编号。
3. 登记真实导出的 JSON。程序核对版本、证据与答案一致性，按字节保存原件。同一文件去重；更正必须明确引用旧回执，同一人不能占两个独立评审席位。代号与独立性是自述，不构成人类身份验证。
4. 两人判断一致且没有 uncertain 才形成校准标签。有分歧或 uncertain 时生成第三人裁决页；裁决仍不明确则继续保留未定。看过模型结论或用过 AI 的反馈可保存，但排除出独立标签。
5. 来源审核的“质量好”、助手观察、工程预期和模型两票一致都不自动导入此金标入口。

```powershell
# 本批已生成，勿覆盖。下次构建需使用新目录。
python scripts/prepare_audit_calibration_005.py private/essay-audit-calibration-NEW
python scripts/audit_calibration.py receive private/essay-audit-calibration-005 path/to/actual-review.json
python scripts/audit_calibration.py adjudication private/essay-audit-calibration-005
python scripts/audit_calibration.py report private/essay-audit-calibration-005

# 更正只在真的收到同一人的新版答卷时使用旧原件 SHA-256。
python scripts/audit_calibration.py receive private/essay-audit-calibration-005 path/to/correction.json --supersedes OLD_ORIGINAL_SHA256
```

已填完整但未能正式导出，或原评审需要澄清 AI 使用声明时，可运行 `python scripts/prepare_audit_followup.py private/essay-audit-calibration-005 path/to/original.json`。程序核对版本和稿件映射，保留原文件，生成仅供原评审本人使用的离线补正页。补正页沿用原篇号和原意见，只展开逐项校验有问题的篇目，不提供其他评审或模型结论。正式答卷先用原入口登记，更正时引用其原件摘要。草稿单独保存在 pending 目录，补正后的首次正式提交不使用 `--supersedes`。补正页不会代替评审提交。

机器独立评估采用包内 model-dataset.json，作者、版本血缘和人工答案不进入请求。`report --audit-run <冻结目录>` 离线核对模型回执与数据哈希，仅当所有计划裁判均有效且通过时记为“自动候选”。失败、未执行、拒判与分歧均转人工，保留在总分母。自动候选不等于已自动放行。

## 裁决存疑与模型初审

第三人答卷被反馈有误且更正范围未明时，可将指定回执整份单列。程序保留原件并绑定审核包、原件摘要和原因。当前统计只排除这份回执，分歧稿恢复为未定。若收到原评审的正式更正，按上文的 `--supersedes` 登记，新回执独立校验。历史快照仍按当时规则复算。

```powershell
python scripts/audit_calibration.py flag-adjudication private/NEW_PACKAGE ORIGINAL_SHA256 --reason "记录收到的具体反馈"
python scripts/audit_calibration.py report private/NEW_PACKAGE
```

新批次可用同版本代码对仅包含 adapted Q 的运行做离线分流。旧批次 005 的冻结运行和当前分析分别保存，见[复算说明](../validation/essay-audit-calibration-005/README.md#暂缓采信第三份答卷后的复算)。

```powershell
python scripts/audit_triage.py outputs/NEW_Q_RUN private/NEW_QUEUE.json
```

优先复核包括缺失或无效的模型判断、模型结论分歧、不确定或严重问题、材料矛盾、必需材料缺失、单项检查未通过及文末残留的 `</parameter>`。部分覆盖的必需材料只有在同一材料被明确列为轻微遗漏且没有其他优先原因时才可进入轻微提示组。其余轻微提示和模型建议通过的稿件分组抽检。按固定种子、组别和匿名编号的 SHA-256 排序，每组从第 1 篇开始每 5 篇取 1 篇，抽检数向上取整。

试算仅安排复核顺序。轻微提示仍保留原判断，未抽中不等于自动通过。用新样本评估分流效果时，先固定规则和抽样计划，再取得独立判断，覆盖未入选稿件。记录实际人工耗时，分别报告问题稿的送审情况和审核结果。

## 验收合同与尚缺的证据

以下为本项目先行固定的业务目标，不是通用行业标准。代码中的 POLICY 及每个包均保存它们；门槛调整必须另建实验。

| 指标 | 分母 | 拟定门槛 |
| --- | --- | --- |
| 自动候选中的严重内容错误 | 所有自动候选 | 单侧 95% 上置信界 ≤ 1% |
| 严重错误漏放 | 所有人审确认的严重错误案例 | 单侧 95% 上置信界 ≤ 1% |
| 正常稿误报为内容缺陷 | 所有人审确认的正常稿 | 点估计 ≤ 5%，同时报告区间 |
| 自动处理覆盖率 | 所有进入流程的稿件，包括调用失败 | ≥ 70% |
| 人工耗时节省 | 可比任务上的纯人工与辅助审核 | ≥ 50% |

每个安全指标的 95% 是各自的置信水平，不宣称两者联合具有 95% 保证。报告使用精确二项上界；同一作者/原作的重复版本不被当成独立样本，这类分母不计算该上界。未标完的自动候选不计算貌似完整的错误率。

零错误的 100 个独立观察，上界约 2.95%；299 个约 0.997%。这指相应指标的独立分母，不是整批凑满 299 条就通过。必须事先确定样本量，不边看结果边追加直到通过。[NIST 精确二项界](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm)

先完成这 15 篇的流程校准，再扩到约 120 篇真实材料，例如 40 个作者组，每组原作和两家模型稿；当前只占其中 5 组。正常任务流与有严重错误的压力样本分层报告，不能把压力集的错误比例冒充线上发生率。所有被用于修规则的材料继续留在开发侧。最终测试另采新作者/原作，固定主要独立观察、路由、模型、提示词、参数及样本量；若用多个同组版本做推断，须另行设计聚类统计。

耗时另做随机分配或交叉平衡的纯人工/辅助审核对照，计入分流、抽检、纠错与裁决时间。制作金标的耗时不直接冒充上线人工成本。先影子运行，满足门槛后仅在验证范围内启用；持续抽检自动通过的稿件。API 服务、模型、提示词或题材改变后重新验证。[OpenAI 评测指南](https://developers.openai.com/api/docs/guides/evaluation-best-practices)

目前程序明确输出 `acceptance_claim=not_established` 和 `automatic_release_enabled=false`。开发试点的门槛对照即使看似达标，也不会变成正式替代人工的证明。
