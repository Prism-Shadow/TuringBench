# 能直接核对的同题材料

本目录是[研究数据](../../DATA.md)中可在本仓库逐条阅读的部分，包含 4,179 对文本和 21 对图表。每一对已计入对应的领域文件。© 原作品各自的作者与权利人。授权条件随来源而异，复制时请保留本说明、记录中的署名和 [notices](notices/) 下的原始声明。

| 文件 | 任务 | 训练 | 开发 | 校准 | 测试 | 外部 |
|---|---|---:|---:|---:|---:|---:|
| [fiction.jsonl.gz](fiction.jsonl.gz) | 小说同上文续写 | 960 | 334 | 245 | 237 | 0 |
| [technical.jsonl.gz](technical.jsonl.gz) | 算法与架构提案、技术博客续写 | 1,552 | 199 | 282 | 370 | 0 |
| [charts.jsonl](charts.jsonl) 和 [charts](charts/) | 同数据、同字段的静态设计 | 0 | 0 | 0 | 0 | 21 |

把 [explorer.html](../../explorer.html) 下载到本地后用浏览器打开，选择“同题盲看”。其中有上表全部 607 对测试文本和 21 对外部图表。盲看时先显示材料，揭晓后显示文献链接、来源与预测。判别器的测试成绩用该领域完整测试集计算。不得从这个经许可、内容和联系信息筛选的小样本推算总体。

## 数据怎样读

正文为 UTF-8，每行一个对象。`case` 可以连接相应领域文件，`group` 指来源分组，`split` 保留原划分。`year` 表示收录年或被固定的历史版本年份，创作时间可能更早。

* `context` 是展示给模型的上下文。`human` 是历史下文，`ai` 是模型根据同一段上文生成的文字。`prompt` 记录实际任务要求。`clipped` 表示生成时是否达到输出限制，与读文检测器的截取分开。`loc` 可配合文档编号和重建程序查找抽样位置。历史作者看到的完整上下文可能更多。
* `q4` 是 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)，`q25` 是 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。保存生成文字仅供作品对照，不能把其中的事实、观点和署名归给原作者。
* 图表的 `images.human` 和 `images.ai` 包含 PNG 相对路径、SHA-256 和样式。`data` 与 `axes` 为两者共用，`q4-chart` 表示由 Qwen3-4B 选择参数。原稿和模型稿统一经过精简和渲染。21 对中 9 对 PNG 字节相同，仅凭这些像素无法区分。不同字节也不证明视觉有明显差别。详见[图表方案](../../GRAPHICS_PLAN.md)。

## 署名和变更说明

文本均为选段。处理可能包括规范空白、标点和字符，移除链接、标记与其他排版。原文、提示、生成续写单独标注。技术记录 `credit`、`url`、`title`、`license` 和 `change` 给出署名、固定版本原件、标题、授权与变更。请同时核对每份原件的单独声明。以下链接均指向对应项目。

* 1,776 对小说取自 229 本书、139 个来源分组，含中文 273 对、英文 1,503 对。由 [PG-19](https://github.com/google-deepmind/pg19) 与公开电子书档案选出。限定[图书目录](../../sources/book-rights.jsonl.gz)在美国标明公版、列明贡献者且他们的卒年均不晚于 1925 年的版本。`book` 对应目录中的 `book`，可按 `https://www.gutenberg.org/ebooks/书号` 查询。所选档案的收录年在 1994 至 2017 年。删除电子书的封装、前后声明和站点标志后，摘用底层作品片段。书目来源用于研究追溯，未将出版平台名称用于产品背书。其他地区需核对当地权利状态及[原站说明](https://www.gutenberg.org/policy/permission.html)。
* 2,403 对英文技术段落对应 903 份文件和 343 个分组。800 对选自 [Python PEP](https://github.com/python/peps/tree/f2f542d54442d7304b95ff6652ec89b6e6a2d45b)，只选包含明确公版声明的原件。685 对来自 [Swift Evolution](https://github.com/swiftlang/swift-evolution/tree/23405a18e3ebbe69fcb37b0d316aa4ec5a7b6c46)，保留 [Apache 2.0 声明](notices/swift.txt)。382 对来自 [Rust 项目博客](https://github.com/rust-lang/blog.rust-lang.org/tree/9c13875bb1aded2812d9acaf5351238c1a2a08e4)，按双许可中的 [MIT 条款](notices/rustblog.txt)提供。
* 上述技术段落中另有 536 对来自 The Go Authors 与各篇记录所列作者。采用[采集版本的授权页](https://github.com/golang/website/blob/f07bd53eacd2d2fce298fb0ea31be6c21f477159/_content/copyright.md)，内容依 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，代码见 [BSD 许可](notices/go.txt)。每条记录附文章的固定版本链接。变更为截选、去除标记和规范格式。
* 21 对图表来自 [Vega-Lite examples](https://github.com/vega/vega-lite/tree/97ea19e9bbae3179cd501f8776bda75b18758adf/examples/specs)。Copyright (c) 2015, University of Washington Interactive Data Lab. [BSD-3-Clause](notices/vl.txt)。只选无需移除变换、含内嵌数据且通过字段筛选的例子。人类一侧保留精简后的原始设计选择，重绘时可能改变尺寸、留白、标签等。

## 命令行检查

```shell
python -m turingbench.origin.readable show --lang zh --split test --index 1
python -m turingbench.origin.open_pairs show --domain architecture --split test --index 1
python -m turingbench.origin.readable verify
python -m turingbench.origin.open_pairs verify --pixels
```

上面两个展示命令的序号从 1 开始。校验命令重新计算两侧文本的可观察统计量，检查案例、分组、版本和来源。`--pixels` 另需图像依赖，会从公开图表逐张还原测量结果。
