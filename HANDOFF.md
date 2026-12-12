# TuringBench 交接记录

后续更新：用户指定了公共 TuringBench 仓库与三阶段多层目录。最新状态请先读 [PIPELINE_HANDOFF.md](PIPELINE_HANDOFF.md)；本文件保留早期 36 题原型的历史记录。

日期：2026-12-03，Asia/Shanghai。按用户“剩余约 20% 时停止并给出 handoff”的要求，在本轮上下文预留线收尾暂停。**目标尚未完成，当前不能声称达到上游收录标准。** 不需要重新询问用户是否允许继续原定范围；后续恢复应从本记录接续。

## 目标与位置

目标为 community #96：四领域任务、真实人类参照、盲测与细粒度归因、质量不退化、主流模型基线、PenguinHarness RSI 示例及可收录的 RFC 包。用户要求疑问先作合理默认并记录，默认项在 [DECISIONS.md](DECISIONS.md)。未授权向他人发送消息；没有任何外部发布。

- 源码/任务/评测器：`H:\RSI\turingbench`。
- 上游索引本地快照：`H:\RSI\penguin-harness-benchmark`。
- 下载基准为上游 commit `32f5fba71b501e33285edd99cf9679d8efae20cc`，信息见 `UPSTREAM.json`。Git clone 超时后使用固定 revision 的 codeload 包。
- 索引快照的本地 Git 基础提交为 `72bb76f`；这是重新初始化的快照提交，**不具有上游历史**。未来 PR 应从真正的上游 checkout 搬运三个包，不能直接推这个本地基础提交。
- 三个 `packages/penguinharness-benchmark-turingbench-{train,val,test}` 目录尚未提交，处于开发预览状态；没有外部数据 URL。

## 已完成及证据

1. 36 个 AI 辅助题干：4 领域 × 3 场景 × 3 split。结构、来源组隔离及三套索引包格式检查通过；格式通过不代表所有题目环境可运行。
2. 实现严格 JSON/路径/哈希检查、真人来源字段、盲测包与 HTML 评审界面、Q/H/奖励、诊断定位、人工/代理隔离、固定覆盖聚合、bootstrap 和 Elo。
3. 实现模型调用回执、文字/群聊生成、HTML 渲染入口、视频导入入口、文字/事件代理裁判、行为捕获签名、Skill 冻结及 val 选版。后三类环境/流程仍未端到端接通。
4. 自动化测试 28 项通过，覆盖篡改、身份隐藏、重复评审、质量门槛、代理分数隔离、诊断位置、来源隔离、失败覆盖、签名绑定及 test 泄漏。最终结果见 `validation/pytest.xml` 和 `validation/report.json`。
5. 真实 DeepSeek 调用两次，原始产物和回执同时保留在 `outputs` 及可跟踪的 `validation/model-smoke`。群聊 `social-coordination-train` 通过现有客观检查；网页 `visual-web-train` 达到 8192 输出 token 上限截断，被记为失败，未计分。
6. 本机 Chrome 的 Playwright 启动/页面探测通过。完整渲染入口尚未验证，不将启动探测当作视觉评测通过。

**已验证真人参考 0；真人评分 0；完整模型基线 0；RSI 进化轮次 0。** 两次调用均为服务方响应名 `deepseek-v4-pro`，主机 `api.deepseek.com`，并非 Claude。确切不可变模型版本和美元费用未确认。

## 停止时的环境状态

- Windows / PowerShell，Python 3.12.7：`F:\Users\win10\anaconda3\python.exe`；uv 0.9.18。
- 系统 Python 有 pytest、Playwright、Pillow；FFmpeg 位于 `E:\ffmpeg\bin`，Chrome 可用。
- 没有 Docker/PenguinHarness CLI；WSL Ubuntu-20.04 可用，但没有 docker/socket。
- `uv run --with harbor==0.23.0` 获取 schema 失败：PyPI `hpack` 依赖连接超时。没有生成 Harbor schema，也没有跑 Harbor。
- Playwright Chromium 下载停滞后在收尾时停止本任务的安装进程；系统 Chrome 可通过 `TURINGBENCH_BROWSER_CHANNEL=chrome` 使用。不要误认为 Chromium 已安装。
- Git 快照提交已完成。收尾后不应存在本任务的活跃模型、安装或评测进程。
- `.venv` 由 uv 尝试创建，不能假定依赖齐全；测试使用系统 Python。`.gitignore` 排除 `outputs`、`private`、`.venv` 和密钥。
- 凭证仅从已有明确环境变量读取，不输出值、不写入文件。最初少量探测上限为六次模型调用，实际发生两次；后续正式实验应先登记预算和试验清单。

## 下一轮执行顺序

1. **先读源码与本记录，不重建已经存在的任务。** 重跑测试和验证，检查现有未提交差异。将未来变化绑定到任务/数据/裁判/Skill revision；题干改变后旧真人参考必须重新审核。
2. 完成实际可执行环境：浏览器本地应用、桌面沙盒、游戏及可信事件采集；实现独立成功判定和计算延迟/行动延迟分离。对网页、Slides、成片实际渲染并检查，不以 JSON 或文字代替画面。
3. 引入具有明确许可、同题条件和创作声明的真人作品/轨迹，完成独立来源审核、匿名清理和质量批准。当前没有可冒充 human 的数据；若必须等待真实作者/评审，这是真实依赖，先完成其他独立工程工作并记录。
4. 建立人工评审和独立多模态裁判适配器、位置平衡、评审一致性与错误诊断抽查。校准 H 的定义；不要把检测器准确率或模型自评分叫作人工图灵通过率。
5. 根据真实 pilot 制定样本量/统计方案；36 题是工程起点，不能自然支持“显著提升”的结论。完善功能、事实、算法正确性及质量不退化验证。
6. 接通 Harbor/PenguinHarness，运行至少一个真实完整任务后扩到四领域；做受预算限制、包含失败记录的多模型初始基线。
7. 运行 train 多轮 Skill/Playbook 优化、val 选版、锁定 test；与相同模型/预算的原始 Skill 比较，保留真实改进或无改进结果。写 RFC-0002 实验记录，禁止根据 test 再优化。
8. 实现 `readiness.py` 中暂未实现的外部证据验收器；全部通过后发布有真实 URL 和固定 SHA 的数据仓库，再从上游真实 Git 历史导出正式包并准备 PR。没有发布授权时，把最终材料做好再交用户审查。

## 必须优先处理的代码缺口

- `readiness.audit` 的多项验收器是明确的 fail-closed 占位，不能靠修改布尔值完成验收。
- `render.py` 尚无完整集成测试；网络封锁不是完整的不可信代码沙盒；发布需要隔离运行。音轨被剥离，会影响成片任务目标；应设计一致的保留/匿名政策。
- 产物通用导入不能可靠验证图像真实尺寸/视频时长及去除身份元数据；应解码检测，不只信清单字段。
- 人类来源声明与 rater ID 尚未连接真实审核名册；评审 UI 与正式流程需要实际人工 pilot。
- 现有客观质量检查不覆盖网页功能、内容事实、完整剧情约束及算法正确性；不得以关键词和长度替代。
- `rsi.py` 只有冻结和选版，没有迭代执行器；轨迹模块只有签名协议，没有环境。
- CLI 仍有部分畸形数据可能产生未捕获的 KeyError/TypeError；边界校验需要补齐。评审器、聚合器直接调用接口也应加完整 schema 检查。
- 包导出器的非 preview 模式仍包含 Harbor 未验证提示；应在真实验证后更新，不能现在删除提示。当前本地格式校验不是上游官方验证器。
- `tests/test_packages.py` 的零真人参考断言当前针对工作目录，未来加入真人数据时应改成隔离临时目录测试，避免把“目前缺数据”固化成永久要求。

## 快速复现

```powershell
Set-Location H:\RSI\turingbench
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -q --junitxml=validation/pytest.xml
python -m turingbench validate-suite tasks
```

发布前门槛仍为未通过。不要将本交接、测试成功、工程 fixture 或本机 smoke run 作为 Issue #96 已完成的证明。
