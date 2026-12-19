# 在旧版本里找回小说上文与续写

主研究的小说对照有 4,666 对。第一轮按书目日期纳入其中的 4,166 对。逐本定位早期版本后，**全部 4,166 组人类续写和上文，都在 2022 年以前的文本中连续出现**。这是对入选段落的核查。来源判别训练不变，原始数据不重复计数。

| 核查内容 | 英文小说 | 中文小说 |
|---|---:|---:|
| 独立书号 | 485 | 38 |
| 本次取得的历史文本版本 | 2019-09-16 | 2018-09-16 至 2018-10-18 |
| 原始字节与所用版相同的书 | 1 | 0 |
| 只统一换行后与所用版相同的书 | 485 | 0 |
| 上文和人类续写清理后连续匹配 | 3,380 / 3,380 | 786 / 786 |
| 其中留出测试 | 713 / 713 | 84 / 84 |

另 500 对来自有各自记录日期的中文小说档案，不在这批书目核查内。数字是样本对与书号，不能解释为独立作者人数。

## 从来源到具体段落

1. 英文书依照 [PG-19 的发布说明](https://github.com/google-deepmind/pg19)从原存储区查找。443 本来自原资料的 train 分区，42 本来自 test 分区。Origin24 另按首位署名分组，并不采用原来的分区。核对 [Cloud Storage 版本、对象创建时间、大小与 MD5](https://cloud.google.com/storage/docs/json_api/v1/objects)，下载固定版本。将各自文本与镜像中的整本字符串按 UTF-8 比对，原始字节差别均可由换行解释。
2. 在 [GITenberg](https://gitenberg.org/) 找到同号的中文书，选取截止点前的固定提交。例如[《镜花缘》的 2018 年记录](https://github.com/GITenberg/---_23818/tree/12b2ae3889eb324abe3ee6d6e0196612f3cfa231)。逐件核对提交时间、树中的文件名、长度和 Git blob 标识。统一换行后仍没有一本与下载的新版全书逐字相同，因此还需在旧本里查找具体片段。
3. 对照[原采样规则](../../src/turingbench/origin/samples_text.py)，按书号和段落定位符重算样本键，在全部训练、开发、校准及测试记录上核对分组、语言、年份和人类侧测量。中文使用同样的繁转简规则。统一 Unicode 组合形式、实体与指定的引号、破折号、省略号，去掉空白。英文保留大小写。`strict.adjacent` 要求在旧本中连续找到“上文紧接人类续写”。它允许上述规范化，仍保留词语、顺序和标点信息。另有只保留字母、汉字、数字的宽松检查，这批书未用到它来补救失配。
4. 全部 523 本旧版文本都有下载后的 SHA-256。另通过[云端对象列表](https://cloud.google.com/storage/docs/json_api/v1/objects/list)及历史 Git 提交与目录树再次核对。书号、每段的判断字段和版本信息在[逐书证据](sources/book-anchors.jsonl.gz)。可按 `name` 对照[取件清单](sources/files.jsonl.gz)，再按 `case` 连接[小说测量](data/fiction.jsonl.gz)。

该结果提高了这些段落在截止时间前已经存在的可信度。文件和提交日期仍可能存在记录偏差，不能判断早期编辑、抄录和翻译过程是否使用工具，亦不能排除模型在预训练中见过原文。本节没有放宽原有[可公开文本](data/readable/README.md)的筛选范围。

## 如何复核

[核查约定](BOOKS_PLAN.md) · [完整汇总](results/book-history.json) · [核查代码](../../src/turingbench/origin/book_history.py) · [来源分层](SOURCES.md)

离线复算用逐书证据和原研究索引，检查分母、成员、日期、版本与计数。`verify-online` 可选，访问上游存储和仓库，使用 requests 与已配置的 GitHub CLI。上游对象更新、接口限流或删除都可能影响在线核查。

```sh
python -m turingbench.origin.replicate books
python -m turingbench.origin.book_history verify-online
```

若要从原件复做逐字查找，按[完整研究流程](REPRODUCE.md)准备历史取件清单、文本档案和 `work/text.jsonl.gz` 后，在独立工作目录运行 `python -m turingbench.origin.fetch --study book-snapshots`，再运行 `python -m turingbench.origin.book_history collect` 与 `python -m turingbench.origin.book_history summary`。后两步写出研究记录，请在单独的复现副本里执行。
