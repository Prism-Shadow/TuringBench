# 散文判别器真实试运行 002

**结论：未校准；可比测试对为 0，不能报告测试准确率、真人图灵通过率或 RSI 增益。**

预先允许每篇一次客观篇幅修正，共调用生成器 8 次。4 篇最终均正常结束，只有 1 篇符合篇幅。其余 3 对按计划同时跳过，裁判仅调用 2 次，均拒判；冻结的 D_test 没有收到可比样本，实际调用为 0。

生成与裁判均为服务端回报的 `deepseek-v4-pro`（https://api.deepseek.com/anthropic）。实际 10 次请求，预设上限 16；生成 8 次、判别 2 次，未执行网络自动重试。模型别名并不保证服务端权重固定；费用尚未核定。

[全部实验查阅](../essay-discriminator/index.html) · [原始回执摘要与样本清单](manifest.json) · [复算报告](report.json) · [独立核验](audit.json)

## 生成完整性与篇幅

| 来源 ID | 冻结范围 | 最后稿计数 | 尝试数 | 篇幅通过 |
| --- | ---: | ---: | ---: | --- |
| essay-next-gongchen-qiaobian | 1280—1564 | 1506 | 2 | 是 |
| essay-next-yu-wangyuqi | 779—951 | 976 | 2 | 否 |
| essay-next-zhu-hangchuan | 1146—1400 | 1420 | 2 | 否 |
| essay-next-zhu-chide | 2247—2745 | 2162 | 2 | 否 |

## 可复核范围

冻结计划摘要：`e154e44b71fec81518ff216d1f757dcb466fe7f86b8611412294247033090460`。`D_train.json` / `D_test.json` 保存实际配置；`runner_at_freeze.py` 的 SHA-256 与计划一致。独立验证器重建请求提示词摘要，检查来源、正文、标签、角色、配置、证据位置及调用预算。公开 manifest 不含原文或诊断引文，全文级复算需本地忽略目录中的原始记录。

发布报告按原冻结政策复算，新增完整性/篇幅匹配统计和明确判定覆盖率门槛，版本及报告器哈希写在 `report.json`。原始报告另存本地 `report-at-run.json`；原始响应没有更改。新运行还冻结核心依赖文件哈希，旧两轮没有预先冻结这些依赖，不能追溯宣称已冻结。

```powershell
python scripts/verify_essay_run.py outputs/essay-discriminator-002
python scripts/essay_discriminator.py report outputs/essay-discriminator-002
```

当前只有一个生成模型家族，独立真人校准为 0，来源组与有效样本量不足。D_train 与 D_test 用相同服务但隔离数据与反馈，不能当作两个独立模型。训练反馈导出器只提供 train + D_train + AI；测试诊断不导出给生成器。
