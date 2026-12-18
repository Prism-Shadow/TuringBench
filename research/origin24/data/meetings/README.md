# AMI 会议中的下一位发言者

[研究设计](../../MEETINGS_PLAN.md) · [筛选和结果](../../MEETINGS.md)

## 作者和使用条件

原始材料为 [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/)，由 AMI Consortium 及参与机构和标注团队制作。背景见 [Jean Carletta 等的项目说明及论文](https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml)。采用[官方发布](https://groups.inf.ed.ac.uk/ami/download/)的人工标注 1.6.2，遵守[原始许可声明](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)及 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本目录的衍生数据采用同一许可。研究团队筛选了发言、整理相对顺序和角色，重新编码对话行为，修正一个范围，添加下一位发言者及两个摘要标签，计算模型选项分。原作者没有参与本研究或对结果背书。

## 可以检查什么

- [归档信息](archive.json)列出程序读取的压缩包、构造的本地输入、公开标签各自的 SHA-256 和排除数。`selection` 中 `start`、`end`、`ongoing` 分别指恰好起声、恰好结束和持续越过边界。`self` 指刚发言的人。组合用加号表示。组合行互斥，`overlap` 是这些行的合计。`initial` 减去边缘、重叠和下一时刻并列，得到可抽取的机会。
- [机会表](opportunities.jsonl.gz)每行一个 JSON。`case`、`group`、`meeting` 分别标识机会、团队和场次。为便于复核，以固定散列替换原编号，持有原始资料仍可重建关联。`year` 是录制年份。`kind` 有全组提问、单人提问、未标对象和正面评价四种。`act` 数值保留 AMI 原始[对话行为编码](https://groups.inf.ed.ac.uk/ami/corpus/Guidelines/dialogue_acts_manual_1.0.pdf)。不含录音、人名、转录文本或提示词。
- 每次排除刚说话的角色，其余按 ID、ME、PM、UI 次序重新编号 0、1、2。这些数字只在一行内可比。`addressed` 为单一被问者，`recent` 为历史中最近发言过的听众，`visible` 限于显示的前文，`first` 指 4 秒内接下一个实质发言的人。均以 −1 表示无满足定义的人。`lag` 是符合条件的间隔毫秒数，否则留空。`extracted` 和 `linked` 表示这一接话段是否被选中和是否进入逐段摘要链接。两者在无人接话时均为假。
- [选项计分程序](../../../../src/turingbench/origin/meeting_tasks.py)用 `tags` 生成每位候选者每项任务的散列编号。每款模型按编号排序。`scores` 第一行对应等候、开口，第二行颠倒语义。每个数为未对两个选项重新归一化的字母对数概率。下一段的标签和转录均不进入提示。指定对象时使用单列对象信息。`masked` 会拿走这行。
- 研究只比较匿名的分组结果。历史中一个人先说，不代表其他人意愿不强或必须等候。切勿把团队平均结果作为个人评价或会议发言的筛选工具。

## 逐项分数

[Qwen2.5-1.5B-Instruct](q25.jsonl.gz) · [Qwen3-4B-Instruct-2507](q4.jsonl.gz) · [Phi-4-mini-instruct](phi.jsonl.gz)。各有 11,553 条记录，每条保留两种摆法。用 `python -m turingbench.origin.replicate meetings` 可据此重建[全部表格用数](../../results/meetings/results.json)。另有[独立核对程序](../../../../tests/test_origin24_verse_meeting_replay.py)，直接从压缩文件重建匿名身份、每组三个人的选择、最高分、顺序稳定性和建议人数差。
