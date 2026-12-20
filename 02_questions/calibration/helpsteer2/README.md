# HelpSteer2 人工偏好迁移样本

来源：[NVIDIA HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2)，固定 revision `990b2711a36180dd19d9c94b8627844866f8982a`，许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。署名：NVIDIA HelpSteer2 authors。

保留源 preference 文件中前 50 个不同 prompt 的 train 记录，属于方便抽样，不代表整个数据集。文本保持原样，规范化偏好方向并增加来源字段；转换内容详见 import-receipt。正数偏好 response_2，负数偏好 response_1，零表示差不多。

回答由模型生成，偏好标签来自人工；因此可以校准通用文字评分器，不能作为真人作品、拟人度标签或视觉审美标签。该集合不进入 TuringBench 的题目计数和 test。

校准时隐藏 preferred、强度和理由，只呈现 prompt 与匿名 A/B 回答。再交换 A/B 评分，映射回原 response ID。预测 JSONL 每行包含 id、forward_preferred、reversed_preferred，值为 response_1、response_2 或 tie。`calibration-report` 要求完整固定集合，报告两次方向都与人工一致的比例及位置一致性，不丢弃失败题。

目前完成样本迁移；尚未完成 50 对评分器校准实验。不要把人工标签数当作已完成的真人 TuringBench 评审数。
