# 早期问答中能查到同一份答案吗

在 7,429 份开放问答人类稿中，**7,396 份（99.56%）**能在较早资料中查到相同题目和清理后相同的完整答案。另有 33 份英文稿能核到早期题目，完整回答仍只有[最初问答库关联](SOURCES.md)的证据。早期资料可能漏收部分回答，不能从这个缺口反推生成来源。

| 本研究分区 | 全部 | 英文核实 | 中文核实 | 有正文佐证 | 未补足 |
|---|---:|---:|---:|---:|---:|
| 训练 | 4,421 | 2,712 | 1,689 | 4,401 | 20 |
| 开发 | 761 | 472 | 285 | 757 | 4 |
| 校准 | 1,158 | 694 | 460 | 1,154 | 4 |
| 测试 | 1,089 | 658 | 426 | 1,084 | 5 |
| 合计 | 7,429 | 4,536 | 2,860 | 7,396 | 33 |

## 从题目编号到原文

[HC3](https://arxiv.org/abs/2301.07597)的问答对照在 2022 年之后发布。原筛选已经逐题匹配较早语料镜像，保留其中的历史人类答案。[附加方案](QA_HISTORY_PLAN.md)按入选样本逐项追溯，分阶段记录先看到的结果。每份入选答案只计一次。多种档案可以来自同一批论坛发言。

| 核查步骤 | 同时核到题目和回答 | 其中此前未核到 |
|---|---:|---:|
| 英文 [ELI5](https://aclanthology.org/P19-1346/) 与 [KILT](https://aclanthology.org/2021.naacl-main.200/) | 4,027 | 4,027 |
| 中文[百科问答和 WebText](https://github.com/brightmart/nlp_chinese_corpus/tree/c5abad7995d66e0e8eedc97480fdd5422382f76d) | 931 + 1,929 | 2,860 |
| 英文 [Sentence Transformers 问答对](https://huggingface.co/datasets/sentence-transformers/embedding-training-data/tree/f0952284922903339c620681b8506e31884c63b4) | 1,221 | 0 |
| 英文 [ELI5-Category 的四个分区](https://github.com/CeleritasML/eli5c/tree/093eeaab7ab9fb382ad695335243e6ded893fb27/data_creation/dataset) | 533 | 60 |
| 同项目 2017 年 1 月至 2019 年 7 月的[预处理档案](https://github.com/CeleritasML/eli5c/tree/093eeaab7ab9fb382ad695335243e6ded893fb27/data_creation/preprocess_data)，保留题头 | 3 | 0 |
| 同档案按发布时处理方式去掉一个开头标签 | 529 | 3 |
| [2020 年 6 月的 ELI5 Arrow 存档](sources/qa-cache-files.json)，同时要求原分区和两种编号吻合 | 4,535 | 446 |

- 英文 4,569 个问题编号均出现在有 2020 年文件指纹的原清单中。KILT 公开的训练、开发分区共找到 4,052 个相同编号。用 2021 年登记的下载摘要核验了两份文件。对同一个问题可有多条回答，要求其中至少一条与本研究对应。不能用没有公开答案的测试文件证明答案内容。
- 中文采用 2020 年项目页所列两个下载入口。5 个压缩包成员注明 2019 年 2 月，解压后的字节数和 SHA-256 都与本次使用的镜像一致。按文件和行号逐条核对。原始入口和 ZIP 内日期仍可能被更新，早期即已登记文件指纹的英文证据更强。
- 后两种英文资料用 2021 年的固定版本。嵌入训练语料按正文比对。ELI5-Category 和按月记录还要求问题、答案编号都吻合。按月记录有 605 份可定位答案，其中 595 份按原清理条件吻合。早期[合并程序](https://github.com/CeleritasML/eli5c/blob/093eeaab7ab9fb382ad695335243e6ded893fb27/data_creation/merge_reddit_qa.py)去掉论坛标签，故另列一次只去掉题目起首的 `ELI5` 或 `ELIF` 的结果。这是看过初次比对后的补查。
- 标题可包含在更长的提问中。按字母数字和汉字归一化后查找完整标题，回答则须在[原清理规则](../../src/turingbench/origin/qa.py)下相同。首轮只有 1,371 个标题和提问完全一致，全部为中文。答案另做忽略大小写和标点的放宽检查，跨档案去重后没有新增。标题或答案截取相似片段不能单独入选。

## 检查同一个问题下的多份答复

前几轮累计核到 6,950 份。余下 479 份中，455 份在 KILT 公开带答案的分区查不到同一问题，24 份有同题记录但列出的回答不同。后来根据[当时的读取代码](https://github.com/huggingface/datasets/blob/6af4d81c2f444848d6be66a0e3d646da405b9540/src/datasets/arrow_reader.py)找到 Hugging Face 保存的 [ELI5 1.0.0 数据说明](https://storage.googleapis.com/huggingface-nlp/cache/datasets/eli5/LFQA_reddit/1.0.0/dataset_info.json)。取同一论坛的三份 Arrow 文件。HTTP 对象版本、时间、长度与服务校验值都可以再次检查。2020 年 6 月 12 日是对象时间，不能单独证明作者身份。

- 训练、开发、测试三个旧分区分别有 272,634、9,812、24,512 行，与[旧版行数登记](https://github.com/huggingface/datasets/blob/5f4c6e830f603830117877b8990a0e65a2386aa6/datasets/eli5/dataset_infos.json)一致。文件字节数与说明里的逻辑字节数并不相同，未把后者当成文件校验值。全库有 2,369 个清单问题未见于实际文件，但本研究的 4,569 个问题都在。
- 同一问题内再按答案编号查找。4,535 条记录的回答匹配，全部在原清理规则下相同，包含此前尚未核到的 446 条。34 条没有相应的答案编号，其中 1 条有此前核实的证据。合并后仍有 33 条没有同时满足题头和整份回答要求。题号、答案编号和正文都不随代码公布。
- 较早档案与人类稿镜像可能来自同一批数据。找到的记录支持早期存在，不增加独立回答的数量。`case` 连接[新标记](sources/qa-cache.jsonl.gz)与原表。只使用证据补足的子集时，英文可用 `qa_cache.corroborated(row)` 判断，中文同样适用。

## 历史证据较强的测试题

沿用默认文字复核、原问题划分、各半先验和原阈值。每题有一份人类稿和一份 HC3 的模型回答。判定率分母是全部回答，包括未下结论的。区间按问题分组重采样 1,000 次。训练和校准不作变动。

| 测试题范围 | 对数 | AUROC [95% 区间] | 给出方向 | 人类误报 | 模型检出 |
|---|---:|---:|---:|---:|---:|
| 全部 | 1,089 | 0.99975 [0.99939, 0.99996] | 1,911 / 2,178 | 0 / 1,089 | 1,069 / 1,089 |
| 首轮核实 | 1,011 | 0.99974 [0.99936, 0.99997] | 1,778 / 2,022 | 0 / 1,011 | 993 / 1,011 |
| 前几轮补查合并 | 1,017 | 0.99974 [0.99935, 0.99996] | 1,788 / 2,034 | 0 / 1,017 | 999 / 1,017 |
| 加上 2020 年存档 | 1,084 | 0.99976 [0.99942, 0.99996] | 1,907 / 2,168 | 0 / 1,084 | 1,065 / 1,084 |
| 仍未补足 | 5 | 数量太少 | 4 / 10 | 0 / 5 | 4 / 5 |

最终核实组有 261 份回答未给出方向，另有 1 份模型稿被判成人类稿。人类误报未观察到仍不能保证下次为零。该结果只覆盖这批问答库与早期 ChatGPT 的风格组合。[不同生成器与体裁的检验](TRANSFER.md)显示，换用其他任务、语言或档案时，识别效果可能完全不同。文本在早期出现也不能排除机器翻译、自动回复、多人编辑或后续引用。

## 复算

[首轮对照标记](sources/qa-anchors.jsonl.gz)和[补查标记](sources/qa-additional.jsonl.gz)通过匿名 `case` 和[开放问答特征](data/open-qa.jsonl.gz)关联。公开文件仅保留必要的核对标记、分区、[版本摘要](sources/qa-editions.json)和[源文件的 Git 对象标识](sources/qa-revisions.json)，不含论坛账户、发言编号或正文。

```powershell
python -m turingbench.origin.replicate qa-history qa-additional qa-cache
python -m turingbench.origin.qa_more verify-online
python -m turingbench.origin.qa_cache verify-online
```

第一行从公开标记复算[首轮统计](results/qa-history.json)、[追加统计](results/qa-additional.json)和[最终复查](results/qa-cache.json)。第二行选用，需要网络与 GitHub CLI，核对补充版本时间与 66 个文件的 Git 标识、一个大文件指针。第三行检查四个公开对象的存档元数据，只读取公开文件响应头。要重新比较原文，按照[完整工作流](REPRODUCE.md)在独立目录生成问答对和特征表，然后执行 [qa_history](../../src/turingbench/origin/qa_history.py)、[qa_more](../../src/turingbench/origin/qa_more.py) 和 [qa_cache](../../src/turingbench/origin/qa_cache.py) 的 `collect`。在取得资料前确认来源和研究用途，原始记录留在本机。
