# 七言历史对照与续写

[结果](../../VERSE.md) · [分析约定](../../VERSE_PLAN.md) · [档案提取和任务](../../../../src/turingbench/origin/verse_archive.py) · [逐字复核](../../../../src/turingbench/origin/verse_study.py)

## 历史诗歌

历史诗歌取自 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry/tree/8209a320391809e6fc7bec2055ce8b25ea6f5e68/json)，使用 2021 年 12 月快照中 `json/poet.tang.*.json` 的 58 个分卷。数据库版权声明为 Copyright (c) 2016 JackeyGao，按 [MIT 许可原文](LICENSE.txt)保留。作品署名和篇名随记录保留。使用中文简体作为计量和续写输入。`history.jsonl.gz` 每行一题。

| 字段 | 意义 |
|---|---|
| `file`、`index`、`entry` | 原始分卷文件、从 1 起的条目号、原记录 ID |
| `author`、`title`、`original` | 档案原署名、篇名、四行文字，移除原有标点 |
| `lines`、`case` | 单字简化的四行、题目键 |
| `year` | 可核实的历史材料快照年份，不推断实际写作日期 |
| `group`、`split` | 简化署名的组键、留出分区 |
| `target`、`options` | 第一行末字能唯一对应的平声韵部和提示用的可选字。未能指定时留空 |

## 韵字

[维基文库《平水韻》2017 年 4 月 17 日修订](https://zh.wikisource.org/w/index.php?title=平水韻&oldid=854913)与[编辑历史](https://zh.wikisource.org/w/index.php?title=平水韻&action=history)。旧籍页标记 `PD-old`。`level.json` 独立存放从此版整理的 30 个平声韵部，去掉附录，在每部内按第一次出现的位置去重。使用 [OpenCC](https://github.com/BYVoid/OpenCC) 的 Python 实现 0.1.7 逐字简化。`body` 只看正文，`chars` 补上韵目的尾字。对维基文库编辑和本表整理适用的分享要求，保留署名、链接和 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 条件。韵表与其他档案、模型和程序的许可各自独立。

## 模型提交

[answers.jsonl.gz](answers.jsonl.gz) 按历史题目的顺序，每行保存题号和三款模型的结果。`plain` 是普通条件，`hint` 是附 24 字的同题条件。`lines` 是恰可分为三句的 21 字候选，是否符合原分行及不重复起句的要求另看 `strict`。`loose` 可放宽分行。`segments`、`characters`、`nonhan`、`echo` 分别记录切分长度、汉字数、其他字符数和是否复述起句。`request` 是固定请求指纹，`tokens` 为回复词元数，`clipped` 记录触达上限。`non_answer` 标明因出现非答案标记整条丢弃，格式不通过。此时空数组描述的是可用文本。一次[中断](../../VERSE_PLAN.md#执行中断与计数)造成对应的回复词元数和触顶信息未知，触顶计数只含已知项。

## 核查

`archive.json` 留有历史快照摘要。原分卷按文件名排序，对每个分卷原字节取 SHA-256，依次合并 32 字节摘要再取 SHA-256。[清单](../../sources/files.jsonl.gz)列出每个原件的来源、字节数和校验值。历史统计可以通过 `python -m turingbench.origin.replicate verse-history` 复查。
