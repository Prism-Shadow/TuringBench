# 散文判别器真实试运行 001

**结论：未校准；可比测试对为 0，不能报告测试准确率、真人图灵通过率或 RSI 增益。**

6 篇均正常成稿，但只有 1 篇符合篇幅。旧版仍对全部 12 篇正文调用裁判：2 次证据引用校验失败，2 篇原作被认出。全量分类统计仅用于排错，不能作为公平测试成绩。

生成与裁判均为服务端回报的 `deepseek-v4-pro`（https://api.deepseek.com/anthropic）。实际 18 次请求，预设上限 18；生成 6 次、判别 12 次，未执行网络自动重试。模型别名并不保证服务端权重固定；费用尚未核定。

[全部实验查阅](../essay-discriminator/index.html) · [原始回执摘要与样本清单](manifest.json) · [复算报告](report.json) · [独立核验](audit.json)

## 生成完整性与篇幅

| 来源 ID | 冻结范围 | 最后稿计数 | 尝试数 | 篇幅通过 |
| --- | ---: | ---: | ---: | --- |
| essay-next-gongchen-qiaobian | 1280—1564 | 1320 | 1 | 是 |
| essay-next-niaoqi-hewan | 3857—4713 | 2696 | 1 | 否 |
| essay-next-yu-liukaiqu | 1327—1621 | 1304 | 1 | 否 |
| essay-next-yu-wangyuqi | 779—951 | 979 | 1 | 否 |
| essay-next-chuxia-tianye | 2769—3383 | 1259 | 1 | 否 |
| essay-next-boru-chanyi | 4208—5142 | 2126 | 1 | 否 |

## 可复核范围

冻结计划摘要：`d66e7208cb37350dc7238da2d35dcbc59dccf52de89726d3036fee224eab78a5`。`D_train.json` / `D_test.json` 保存实际配置；`runner_at_freeze.py` 的 SHA-256 与计划一致。独立验证器重建请求提示词摘要，检查来源、正文、标签、角色、配置、证据位置及调用预算。公开 manifest 不含原文或诊断引文，全文级复算需本地忽略目录中的原始记录。

发布报告按原冻结政策复算，新增完整性/篇幅匹配统计和明确判定覆盖率门槛，版本及报告器哈希写在 `report.json`。原始报告另存本地 `report-at-run.json`；原始响应没有更改。新运行还冻结核心依赖文件哈希，旧两轮没有预先冻结这些依赖，不能追溯宣称已冻结。

```powershell
python scripts/verify_essay_run.py outputs/essay-discriminator-001
python scripts/essay_discriminator.py report outputs/essay-discriminator-001
```

当前只有一个生成模型家族，独立真人校准为 0，来源组与有效样本量不足。D_train 与 D_test 用相同服务但隔离数据与反馈，不能当作两个独立模型。训练反馈导出器只提供 train + D_train + AI；测试诊断不导出给生成器。
