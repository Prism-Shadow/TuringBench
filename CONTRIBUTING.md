# 横向扩展

三个阶段使用相同的 `family/problem` 键，例如 `visual/slide-aesthetics`。每个问题有自己的定义、题目、rubric 和审核文件，不需要编辑一个巨大的共享表格。

1. 只贡献问题定义：创建 `01_domains/<family>/<problem>/problem.json` 与 README，参照现有目录。写一句话问题描述，将未经证实的差距标为待实测。运行 `sync-catalog` 更新 CSV。
2. 贡献题目：在 `02_questions/<family>/<problem>/questions/` 新增独立 JSON 文件，配同级 `rubric.json`。初始目标 50 题；贡献者可以逐步补齐，`check` 报告未完成项，`check --require-full` 要求全部达标。
3. 贡献审核：复制审核空表到自己的临时文件，实际阅读题目和来源后填写。运行 `record-review` 保存不可覆盖记录，再运行 `review-queue` 更新状态。不要填写不存在的人工身份。
4. 修改题目时更新 `content_sha256`。旧记录仍保留并显示 stale，必须重新审核新版本。对裁决分歧给出明确证据；程序不会把多数票静默当作已解决。

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python -m turingbench.pipeline sync-catalog
python -m turingbench.pipeline check
python -m turingbench.pipeline check --require-full
python -m turingbench.pipeline record-review path/to/completed-review.json
python -m turingbench.pipeline review-queue
python -m pytest -q
```

`scripts/build_pipeline.py` 只补充缺少的初始种子文件，不覆盖已存在的题目或贡献者描述。新增条目以目录为准，不需要往该脚本里登记。重新生成 Excel 使用 `scripts/build_catalog_workbook.mjs`，需要 `@oai/artifact-tool`；CSV 不依赖该工具。

同一基础情境、原文、作者或会话的变体需按实际泄漏风险分组。仅通过 ID 检查不能证明统计独立性。候选数、人工通过数和最终可执行 benchmark 数必须分别报告。

仓库中的原始聊天、密钥和评测器私有映射不应提交。保留第三方许可；代码的 Apache-2.0 不会覆盖外部数据的原许可。
