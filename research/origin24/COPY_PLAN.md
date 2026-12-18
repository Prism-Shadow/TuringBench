# 中文文案和对话的溯源复核

2026-12-17（上海）。已看到主分析、来源核查和按材料年代证据分层的初步结果，也已读取另两份压缩包、完成对齐和重算输入特征。以下文案干预在复原用稿的来源预测前记录。原训练结果保留，直接用现有模型和固定校准值。补充材料不参与任何已有检测器或阈值的训练和选择。

## 为什么要重做

模型对中文文案的来源排序异常容易。检查[文案数据](https://huggingface.co/datasets/shibing624/AdvertiseGen/tree/5e66c32b4f0d6c9f8a3ab137282d6734fb25f37d)时发现 3,598 篇中有 1,099 篇带 `<UNK>`、152 篇带 `BRAND`、52 篇兼有。它们只在人类一侧出现，可能让模型识别的是处理过程。核对 [Shao 等人的论文](https://aclanthology.org/D19-1321/)和[作者 2020 年的仓库](https://github.com/ZhihongShao/Planning-based-Hierarchical-Variational-Model/tree/f100be86e41f111a15eeba13159877c55b5ae320)指向的[作者档案](https://drive.google.com/open?id=1vB0fT1ex2Tsid-i5s-jqdz9QUFbCh0CO)。原始文案、属性归并时的编辑稿、训练版三个文件在 ZIP 内均标记为 2019-10-04。档案时间与作者发布说明相互支持，文件日期本身可以被改动。

* `study` 是主研究的人类侧。以档案 `data/processed/train.jsonl` 对应位置的属性多重集和文案核验，忽略分词空白。3,597 条在常规清理后匹配，一条需要额外解除三层 HTML 实体转义。
* `assigned` 使用 `data/processed/attribute_assigned_data.jsonl` 中同一商品的文案。先按档案内部商品键定位，再要求镜像中每个非占位部分完整顺序匹配，仅允许占位符处有非空缺口。去除分词空白。该版本保留部分品牌替代、标点和大小写变换。它与主任务有 27 份属性表存在差别，原题中少了材质或颜色标签。
* `original` 取 `data/data.jsonl` 中对应商品原稿，去除每篇都有的固定栏目名“设计亮点”并做通用清理。商品键在 3,596 个案例中唯一。另两例各有两个候选。查看候选差异后，以 Python `SequenceMatcher` 和上一步对应文案的相似度区分，选中者均超过 0.94，另一篇均低于 0.25。此为事后规则。公开记录保留候选数及相似度，不包含内部商品键和原文。

## 比较方法

人类三个版本与同一模型稿共享原来的提示和 518 个测试题，不能相加当成新样本。在同一 CPU 和精度下重新计算四篇材料的结果。对比跨域模型、可解释统计模型与直接读文，后者仍要求逐段复算。沿用基础校准及拒判，报告 AUC、误报、检出和覆盖，以及同一历史稿在不同处理后触发的误报变化。另列 169 个含占位符、349 个无占位符的测试题，以及属性完全对应的 514 题。比较相同属性目标上的覆盖、缺少给定材质、出现未给出材质词。按原组重采样，不对多个结果另作显著性筛选。此检查测量固定模型对文件处理的敏感性，训练数据本身仍有占位符，不能判断重新训练后会得到什么结果。

## 中文对话

[LCCC](https://arxiv.org/abs/2008.03946)的[发布说明](https://github.com/thu-coai/CDial-GPT/tree/81064865221d3503251d633f3d0b651004c938a6)指向[原始压缩包](https://drive.google.com/file/d/1oobhYW_S_vPPzP5bLAUTIm7TaRzryxgW/view)。训练文件标记为 2020-09-13。与 [Parquet 镜像](https://huggingface.co/datasets/thu-coai/lccc/tree/273218e36cde479989a727905424919f1bd3b111)逐行比较完整消息数组、行序和长度。核对本研究的每一例最终回应与可见上下文，输出[比对记录](results/lccc-history.json)。此项发现不涉及变更文本。

最初将这两项作为仅依赖语料说明的来源，在[第一版分层](results/vintage.json)中保留这一保守口径。[新增证据](results/zh-provenance.json)把两项另记作已核对档案，保留各自的公开链接年份、实际成员日期与变换差别。
