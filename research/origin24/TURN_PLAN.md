# 接话提示的敏感性复测

2026-12-17（上海）。这是看到主实验和追加行为实验[接话结果](results/actions.json)后设计的解释性对照。保留原判断、阈值和训练。先固定下面的分析，再跑改写版。只在本地处理历史消息。

在主动说话 198 个窗口的 1,266 个机会、知道何时沉默 809 个窗口的 6,021 个机会中，固定历史消息、代号、角色、提问、选项和随机顺序。模型不知道下一位说话者。每个机会独立预测一次，不把模型选择写回。只改 `Everyone can respond.` 与 `Do not answer the conversation.` 中间的一句。沿用[行为对照](BEHAVIOR_PLAN.md)界面与两个互逆选项顺序，对 Qwen2.5-1.5B、Qwen3-4B 和 Phi-4-mini 都重跑以下四版。

| 编号 | 夹在中间的一句 |
|---|---|
| wait | Prefer waiting if the exchange belongs to someone else or there is nothing useful to add. |
| neutral | Consider the recent conversation and decide which of the two options fits the current situation best. |
| short | 省略 |
| speak | Prefer speaking if the exchange concerns your interests or there is anything useful you can add. |

三条非空指令各 16 个空格分隔词。词元数、条件从句和信号强度可能不同。`speak` 也没有要求无条件接话。可以归因到整句替换，不能归因到单个词。`short` 补查缩短指令的结果。对原两款行动模型报告 `wait` 与先前保存的同选项结果的差异，用以估计更换批次带来的波动。主实验 Qwen2.5 用另一种字母排版和按分数抽样，无法与这里的贪心决策直接等同。

**主要对照**为 `neutral` 减 `wait` 的接话选择率。每个窗口先对机会取平均，再在同一领域等权平均窗口。按记录日从 19 组有放回抽 2,000 次，以配对均值差的 2.5% 和 97.5% 分位数表示条件区间。另列 `short` 与 `speak` 和基准的差值、改变决定的比例、两种顺序的单次首选一致度、两个合法字母的总质量、二选一归一化接话分和历史的差异。

**预测与频率分开。** 用全部机会计算选择接话数、真实接话的召回率、未接话时误猜率、接话分的 AUC 和 Brier 均方误差。另与一律等待、使用主训练分区同域接话比例比较。按两个排列的同语义选项平均对数分再归一化。此分数只在给定选项中有意义。历史是否接话、模型是否预测到和当时是否应该接话是三个不同问题。额外对照为描述性分析，不做多重假设的确认性检验。
