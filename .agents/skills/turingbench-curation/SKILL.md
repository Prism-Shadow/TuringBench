---
name: turingbench-curation
description: "为 TuringBench 采集可追溯的真人作品，建立时代、篇幅和素材一致的生成任务，检查来源与熟悉度，并导入独立人工审核。用于补充散文或扩展其他领域的真实参考集；不用于模拟人类评审。"
---

# TuringBench 采集与审核

优先使用会话中已知的 TuringBench checkout；其次检查当前目录、父目录及一层下的 TuringBench 目录，核对 `pyproject.toml` 和 `03_curation/`。找不到再询问仓库位置。所有命令从仓库根运行，不硬编码某台机器盘符。

## 运行

批量素材预审先读仓库 `00_methods/humantalk-audit-v4.md`。使用 `scripts/essay_audit.py` 的 `brief` 任务对照原作品和提取的事实素材，检查数字、否定、确定性、人物知识范围、关键遗漏及原作表达泄露。原文和模型诊断留在 `outputs/` / `private/`；只有匿名的共同写作条件交给生成器。`brief_gap` 回到采集环节修订新版本，不能替模型补齐隐藏知识后追认通过。这个检查不证明客观史实或作者身份，模型预审与真人接受分别计数。

1. 读 `00_methods/essay-sampling-v2.md`、`00_methods/human-works-collection.md` 和本 Skill 的 [schema.md](references/schema.md)。查看已有记录与 Git 改动，保留现有实验与人工回收文件。
2. 按用户范围收集：中文优先，允许英文；作者有可信创作资历，但避开高辨识度教材名篇。区分“有名作者”和“容易认出的文章”。优先作者/出版社/期刊/可靠文库的具名原文，记录真实出处与发表证据。搜索结果是线索，全文和署名都要核对。
3. 小批量取得快照，核实全文边界、版本、字数和许可。默认公开链接、元数据和自行编写的任务；来源正文进 `outputs/`。不绕过登录、付费墙或抓取限制。工具不能访问时换可访问来源，保留失败原因。
4. 反推事实性素材，不复述原句、修辞及结尾。明确叙述年代、回忆年代和未知项。私人经历作为写作设定，不冒充独立史实。史实、科学数据不确定时先核验，或从评分依据中排除并标注；不要要求生成器猜隐藏知识。保存原始 AI 提取与另行修订记录，禁止替 AI 修订记录标上真人。
5. 按作者/原作分组后运行检查。只有元数据、素材、匿名导出与本地正文校验都通过，才能称为可试生成候选。正式接受仍需真实独立审核。

```powershell
python -m pip install -e ".[curation]"
python scripts/essay_corpus.py check --cache outputs/essay-next-001
python scripts/essay_corpus.py build
python scripts/essay_corpus.py export essay-next-gongchen-qiaobian outputs/task-input.json
python scripts/essay_corpus.py fetch essay-next-gongchen-qiaobian outputs/refetched-essays
python scripts/essay_corpus.py review-form private/curation-reviewer-01.json --reviewer reviewer-01
python scripts/build_essay_review.py private/curation-reviewer-01.html --cache outputs/essay-next-001 --reviewer reviewer-01
python scripts/essay_corpus.py review-import private/curation-reviewer-01.json private/curation-intake-01.json --cache outputs/essay-next-001
```

导出路径不可覆盖。审核网页提供原文与条件、空白选项、草稿导入导出和部分完成提交；含全文，只能放在忽略目录。用户交回网页下载的审核 JSON 后，将它的真实路径传给 `review-import`，不要导入空白表单或草稿。原文引用错误必须反馈修正，不代填人的判断。更正表单保留原件并明确取代关系，不能把一个人的两份导出算成两个人。

用户也可直接在聊天中提供整体审核意见。若覆盖范围不清，先确认具体作品；已有明确确认就不重复询问或要求重填表。把原话与范围确认保存到 `private/`，公开仅保留匿名的定性结论、作品 ID、数据版本和私有回执摘要，放在集合的 `qualitative-reviews/`。只记录用户实际说出的质量、熟悉度或素材公平性；不编造数值评分、逐字引文、时代/篇幅核验或真假判断。`essay_corpus.py build` 分别汇总整体反馈人数和覆盖篇数，不将其转成正式接受或判别器盲测成绩。

## 交付检查

给散文评审写页面、选项或聊天答疑时，沿用「共同写作条件」「素材」「原句」三个名称。把「素材」标在共同写作条件的逐条素材列表上，把「原句」标在逐字摘出的正文旁。两个操作步骤称为「盲评」和「素材核对」。含义以仓库 `00_methods/essay-sampling-v2.md` 的「评审用词」为准。

按独立小节采样时记录原刊、作者、段落起止、去标题规则和正文摘要。用 `python scripts/collect_paired_sources.py outputs/essay-source-candidates-003` 复核第三批三份实名发表记录。两篇作品采用相同的共同写作条件。在素材中注明叙述者知道哪些事实、哪些事情尚未确定。

当任务同时需要用户判断来源与内容，先给实际生成的 `private/essay-paired-003/index.html`。用户锁定盲评后进入素材核对。恢复现有页面用 `python scripts/essay_review_desk.py build`，按 `validate`、`receive` 接收同一评审的部分或完整 JSON。匿名包、答卷和密钥分存，本批唯一评审单位为“版本＋评审代号”。登记素材核对结果时，沿用评审在页面上选定的选项。

报告来源条数、独立作者数、可试生成数、独立审核数及正式接受数，分别列出。给出离线查阅页、CSV、匿名任务导出和未完成核验项。新领域保留相同来源/版本/隔离协议，再增加该模态的正文或轨迹抽取器；不得将本散文程序声称为 PPT 或视频已验证实现。用户已有持续授权时完成必要采集、文件修改与核验，不额外插入审批流程。

## 五篇扩充候选 004

新增小批次参考 `03_curation/collections/essay-paired-004/README.md` 与 `validation/essay-paired-004/README.md`。`run_essay_expansion.py build` 将原文段落依据、实测篇幅和匿名条件写成可核对目录；`review` 生成离线审核网页，`validate-review --review <文件>` 检查真实导出的版本和完整性，不代填人的意见。

必须说明取样是整篇、独立小节还是连续片段。片段承接依赖也属于公平性审核范围。推测、未知与拟人化心理不能在抽取中升级成已证实事实。旧审核意见可以形成开发对照句；助手重写的句子及预期标签必须标为助手开发数据，不冒充新增真人投票或独立考试标签。

中转站要求官方 CLI 时，按其支持的接口运行，不伪造客户端身份。切换传输建立新的冻结运行并保留旧失败。来源隔离的纯文本生成关闭工具、技能、MCP、自动发现上下文和会话复用；明确模型身份由中转站报告及参数差异。`run_essay_cli_pilot.py` 展示此流程，凭据只从用户指定文件读取到本机进程环境。

## 收到来源审核后的修订

用 `python scripts/receive_expansion_review.py receive <实际下载的审核JSON>` 接收本批真实答卷。原件按字节留存并绑定版本；重复导入同一文件不增加评审人数。公开只登记匿名选项与处理结论，原始代号和备注留在本机。此入口中的 `conditions-002` 修订方案绑定该次真实审核，其他反馈必须重新分析，不能套用。

同时阅读选项与备注。选了“公平”但备注要求调整素材时，保留原始选项，另记修改事项；不覆盖成新的真人投票。素材可保留与经历相关的明确情绪要求，不必把情绪一律移出；允许含蓄表达，不逐字强制情绪标签。写作要求仍放在对应说明中。抒情意象不强制转换成客观事件，明确经历仍须保留。

修改另存新条件版本，标为助手修订待复核。范围意见尚不明确时，展示具体方案与前后对照，复核页只列受影响条目。逐篇接收实际选择：本批 `receive_expansion_review.py receive-revision <实际文件>` 登记 conditions-002 复核，`receive-next <实际文件>` 登记 conditions-003 确认。两篇现均已认可，重生成完成后转入 `regeneration_review.py build` 的新稿集中核对，不再要求重复确认同一条件。一个人的连续复核不增加独立评审人数；旧十篇稿件与旧成绩保留。其他反馈须单独分析，不套用绑定本次答卷的修订方案。

## 独立内容校准 005

继续可靠替代人工审核验证时，先读仓库 `00_methods/audit-calibration-v1.md`。沿用已确认的共同写作条件；按作者/原作合组，正文版本与条件摘要一一绑定。来源质量、条件认可、助手观察与内容金标分别记录。005 的 15 篇只来自 5 个既有作者组；不要算成新增 15 个独立来源，也不要重新要求审核已确认条件。

新任务可用 `material_rules` 明确必需信息、情绪、可选背景和未知事项；规则改变另建条件版本。两位未见机器结论的人独立完成内容标注，真实答卷由 `scripts/audit_calibration.py receive` 接收；同一人的更正不增加人数。分歧交第三人裁决，仍未知则保留。先验证这套工作流，再扩到 100–200 条校准材料，最终测试另留新作者。

## 接收定点核对后的交接

004 的五处原句判断现已收回，见 `validation/essay-paired-004/content-human-001.json`；后续九次模型调用的修订结果见 `validation/essay-paired-004/repair-001/README.md`。同一评审的后续内容判断不增加独立人数；实际选项、助手观察、机器检查与整篇验收分别记录。

已确认的共同写作条件和合理细节无需重复确认。只读修改页沿用「共同写作条件」「素材」「原句」，显示修改前后与仍未解决的问题。必要素材的关系语义要明确，但不要为了追认模型错误而偷偷改素材；角色归属修错属于生成问题。本轮机器通过仍有未解决人物关系，不据此扩大为正式接受。

## 直接表述：正文与采集记录分开

按 `00_methods/direct-expression-v1.md` 使用四类线索：防御性措辞、自证说明、验证过程残留、多余的来源引用。采集时区分作品正文、网站附属内容与采集记录，双方使用同一展示规则。只分离明确的页脚、转载和采集信息，不改写真人原作以迎合风格；原作正文里已有这些表达仍原样保留。

出处、许可、真人创作证据和审核回执继续存入来源卡或私有记录。反推素材保留事实、关系、知识范围与必要归因，写作指令另放；不把“已经核验”“不得编造”等说明塞进必须复述的素材。新候选入口 `scripts/direct_expression.py request curation` 仅导出边界建议请求，不自动删原文；必要学术引用、新闻归因和故事中的迟疑均须按用途判断。
