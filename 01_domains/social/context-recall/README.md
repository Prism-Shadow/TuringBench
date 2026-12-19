# 上下文承接

检验多话题对话中能否抓住指代、旧约定和当前问题。

这是待实测的差距假设，不能作为模型能力结论。

- 交付：一次 speak 或 wait 决策，可选一条不超过 60 字的消息。
- 观察维度：指代准确、旧信息取舍、话轮衔接。
- 评分：任务质量门槛通过后，再评价情境适配及以上三个维度。
- 目标：50 道候选题，经人机审核后筛选。
- 原始题目与 rubric：../../../02_questions/social/context-recall/
- 审核状态：../../../03_curation/social/context-recall/

修改本目录 problem.json 后运行 sync-catalog；总表由目录自动汇总。
