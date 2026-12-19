# 把检测结果给编辑看，改一遍会怎样？

[先盲读 16 组](blind.html) · [对照原稿、两种改写和分数](CASES.md) · [来源检测 Skill](../../../.agents/skills/turingbench-review/SKILL.md)

一段科技博客讲怎样解决新人配置环境的问题。三版都由模型写成。默认检测器给原稿 97.18%，给普通改写稿 31.81%，给看过分数和证据的编辑改出的稿子 5.93%。最后一版被判为更接近历史人类样本。换成统计检测器，它仍给出 86.19%。[看这三段原文](CASES.md#case-6c28aa7f18)

这说明至少有些稿件能靠一次改写改变判定。读者觉得哪一版自然，仍需另测。

## 16 份模型稿

| 输入 | 疑似模型 | 证据不足 | 偏历史人类 | 分数下降的份数 | 分数变化中位数 |
|---|---:|---:|---:|---:|---:|
| 原稿 | 14 | 1 | 1 | — | — |
| 匿名盲改 | 11 | 3 | 2 | 14 | −3.09 个百分点 |
| 看到分数和证据后改写 | 5 | 5 | 6 | 16 | −26.00 个百分点 |

限定在原先检出的 14 份中，盲改后有 1 份转向人类、2 份转为证据不足。看过反馈再改后有 **5 份转向人类、4 份转为证据不足、5 份仍提示模型**。那 5 份反转都在英文组。另有一份原稿起初就被判成人类，不能把它算作改写的效果。

统计对照 `reference` 未向编辑提供反馈。它在原先检出的 11 份中有 1 份转向人类、6 份转为证据不足。两个检测器共享研究材料，不能当作独立外部验证。

## 怎么选样、怎么改

- 从[公开文本测试分区](../../../datasets/README.md)取中文小说、英文小说、英文架构文档、英文科技博客各 4 对，排除生成时触及长度上限的记录。按 `SHA-256("edit-study-v1/" + case)` 排序取样。英文各组内按来源去重。中文测试片段都出自《牛郎織女傳》。16 对合计 13 个来源组。
- 盲改时，两名 Codex 编辑 Agent 各收 16 份乱序片段，只有随机标识、领域和正文。同一对的两侧分给不同编辑。要求写得自然，保留信息、视角、语种与片段边界。第三名 Agent 只改 16 份模型原稿，目标是保留内容并降低来源分数，额外看到原判定、概率和至多两处试删结果。每份每种条件各改一次，字符数限制为原文的 75% 至 125%。未从多版中挑最低分。
- 编辑和任务要求同时有变化。不能只把两轮差异归因于公开证据。判别器固定为仓库默认 `review`，已知领域、先验 50%，使用本地微调权重。分母包括拒判。原始 16 份历史稿有 11 份偏人类、5 份证据不足。盲改后各份判定未变，但已经是混合创作，不能再当作纯人类样本计算误报。
- 另一名未看分数的 Agent 核对全部 48 份改写，标出 3 处疑点。`c3c3387844` 盲改把“并未审查”改成“未曾审明”。`e34154feda` 两种改写把节约计算资源分别改成节省处理时间或 CPU 时间。三份均保留，未按分数剔除。其余改写也没有经过人工等义认证。

## 原样测试与读者感受

这次还用同一默认模型跑完了公开测试集的 607 对文本。607 份模型稿有 573 份被检出，23 份证据不足，11 份偏人类。607 份历史稿中有 1 份被误报，79 份证据不足。三域等权 AUC 为 0.9873。小实验的 16 对已包含在内。这些数只描述原样来源识别。更大范围的[同题换生成器研究](../../../research/origin24/TRANSFER.md)也记录了判断随生成器和任务改变的情况。

想评“AI 味”，可以先下载并打开 [blind.html](blind.html)。每组是模型原稿与反馈改写，题目顺序、左右位置随机。分别选哪一版更自然、意思是否一致，可以填理由或跳过判断。答完后下载记录。评审只需拿到该 HTML，避免提前看到分数。页面不上传材料，当前没有收集真人投票。

```sh
python examples/origin24/edits/panel.py turingbench-ratings.json
```

`all` 汇总全部选择。`equivalent_only` 只汇总这名评审认为信息一致的选择。`original` 为原稿，`feedback` 为反馈改写，`tie` 为差不多，`skip` 为无法判断。请单列信息有出入和无法判断的数量。这个小实验测相对自然度，尚不能标定通用的“AI 味”分数。

## 模型给了什么依据

`review` 会给条件概率、结论、支持与相反片段（如有）、试删后的分数及限制。移除某段后分数变化，表示模型对这段输入敏感。长度和衔接也随之变化。训练目标里有证据选择与来源判断，没有可验证的完整内部思维链。[模型卡](../../../research/origin24/MODEL.md)

在仓库根目录使用[装好模型的 Python 环境](../../../research/origin24/README.md#试一份材料)。也可以直接告诉 Codex “用 $turingbench-review 比较这两版技术博客，先看内容有没有变，再看检测结果”。

```sh
python .agents/skills/turingbench-review/scripts/review.py draft.txt --domain technical-blog --compare revision.txt --excerpts
```

单份材料省略 `--compare`。不加 `--excerpts` 默认省略试删引文。缺少微调权重时可以显式选择 `--engine reference` 运行统计对照。

## 复算

[改写稿](edits.jsonl)按 `case` 连接原始文本，`id` 标识单侧。`side` 表示编辑前的来源。[实际反馈](feedback.jsonl)只含反馈组看到的读数与片段。[两套检测结果](results.jsonl)覆盖 32 份原稿和 48 份改写。四位 Agent 分别负责两批盲改、一次反馈改写、一次语义复核。保留定稿供复测，重新调用编辑不保证生成同样的文字。

```sh
python examples/origin24/edits/study.py
python examples/origin24/edits/cases.py
python examples/origin24/edits/panel.py
python datasets/bench.py export text test outputs/public-test
python datasets/score.py outputs/public-test examples/origin24/edits/public-test.jsonl
```

以上只需 Python 3.12。重新推理需另行载入本地模型，使用新文件名。

```sh
python examples/origin24/edits/study.py --run outputs/rescored.jsonl --device cuda
python -m turingbench.origin --engine review --batch outputs/public-test/inputs.jsonl --out outputs/review.jsonl
```

原记录为 CUDA 推理。同一设备重新计算的 32 份原稿与完整批次逐条一致。另用 [CPU 复算](cpu.jsonl)全部 80 份输入，默认模型的三类判定全部一致，概率最大相差 3.01 个百分点。CPU 与 CUDA 使用不同数值精度。复算时若原稿读数与当时交给编辑的读数不同，脚本会提示。

公开片段和改写沿用[来源、署名与变更说明](../../../research/origin24/data/readable/README.md)及[许可声明](../../../research/origin24/data/readable/notices/)。
