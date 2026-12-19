# 采集卡片与审核

仓库入口：`03_curation/collections/essay-next-001/record-index.json`。每项是一个独立作品，正文页数不能冒充作品数量。

散文卡片 schema 为 `essay-source-candidate/3`，已有 20 张可作模板。字段责任：

- `source`：作者、作品、原网址、版本网址、出版信息及证据不确定性、源文件 SHA-256、许可状态、作者组。
- `reference_scope`：页面选择器，非空段落 `[start,stop)`，剔除项，原文正文 SHA-256。必须人工或 agent 读上下文确认边界，不接受整页导航文本。
- `presentation_sha256`：OpenCC 0.1.7 t2s + NFC + 共用换行规则后的正文。原始快照不改写。
- `common_conditions.length`：按 NFC 后 `str.isalnum()` 计数，范围向内取整为 90%—110%。生成前锁定。
- `brief`：叙述年代、回忆年代、视角、素材。注明推断；不把发表日期当作故事日期。不要给生成器作者、作品名、原文、URL或段落顺序。
- `split`：作者组分离的 train / validation / test。任何一篇同作者作品不得跨组。所有变体跟随原作。
- `familiarity_screening`：实际检索的题目、日期、结果和局限。未查过就写 pending，不能把没搜到当低辨识度证明。
- `brief_provenance`：原始模型回执哈希和修订记录哈希；引用逐字存在只说明可定位，不证明概括完整。
- `generation_ready`：只表示本地试生成所需信息齐备；`review_state=ai_screened_pending_human`，正式接受数为 0。

新增条目先复制并修订真实字段；没有取得的原文、署名证据、年代或许可不可用模板值填充。来源不明确则保留 hold，另选可核验作品推进。快照仅存 `outputs/`，需再分发的原文单独核实条件。

复抓网页时允许导航发生变化，但正文哈希必须一致。`fetch` 生成新的 refetch 回执；不得改旧卡片来迎合新网页。若正文确实修订，新建数据版本和实验。

人工表单逐题必须填：质量 1—5、此前是否认出、时代/篇幅/素材可比性、来源是否核验、原文短引文、具体理由、keep/revise/exclude。导入会检查数据版本、重复 ID 与逐字引文。单份完整表单并不证明独立性，也不自动变为正式样本。

另一种输入为 `essay-qualitative-feedback/1`：用户在聊天中给出整体意见并明确确认作品范围。集合下 `qualitative-reviews/` 保存匿名 `reviewer_alias`、唯一 `review_id`、`corpus_sha256`、具体 `source_ids`、三个可为空的定性字段及私有回执 SHA-256。方法固定为 `unblinded_source_selection_chat`，范围必须明确确认。统计按评审代号和作品 ID 去重，不能把整体意见当逐题量表、独立共识或人机盲测。原始来源卡与冻结实验不改写，新反馈作为版本绑定的附加记录。
