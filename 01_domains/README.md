# 阶段一：问题领域

按 `大领域/问题类型/` 扩展。每个问题用一句话描述希望检验的人机差距；未经实测的判断明确标为假设。

```text
01_domains/
  visual/
    slide-aesthetics/
      problem.json
      README.md
  writing/
    fiction/
      problem.json
      README.md
  social/
    proactive-speaking/
      problem.json
      README.md
```

每个目录中的 `problem.json` 是可编辑源。`domains.csv`、`domains.json` 和 `domains.xlsx` 是汇总视图。增加问题只需新增目录，不要直接手改总表与他人的条目。

首轮建议一起看 **PPT 审美、小说/长文写作、主动说话** 三个入口，确认描述粒度。当前其余条目也是候选，不表示这些领域已经测出明确人机差距。

新增大领域也可以使用新的稳定英文目录名。中文名称放元数据中。可先单独贡献阶段一，不必一次交齐 50 题；第二阶段完成时运行 `check --require-full` 核验目标题数。
