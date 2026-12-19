# 问题早已存在，回答能否逐条在旧资料里找到

2026 年 12 月 18 日（上海）。已经看到原有开放问答识别结果，核对了归档地址、元数据、日期、部分字段和文件大小。尚未统计同一回答能在独立历史归档中找到多少。补测在测试后提出，不重新标注或重挑原测试集。

- [已有筛选](../../src/turingbench/origin/qa.py)将 [HC3](https://arxiv.org/abs/2301.07597) 中的候选人类稿和较早问答语料的标题及回答对照。本文逐条核查全部 7,429 个入选的人类回答。保留主研究原来的分区、分组和分数。较晚的生成回答无需早于 2022 年。
- 英文用 [ELI5](https://aclanthology.org/P19-1346/) 的历史分区清单和 [KILT](https://aclanthology.org/2021.naacl-main.200/) 的 [ELI5 train 及 dev 文件](https://github.com/facebookresearch/KILT)。核对 2020 与 2021 年的 [ELI5 元数据](https://github.com/huggingface/datasets/blob/5f4c6e830f603830117877b8990a0e65a2386aa6/datasets/eli5/dataset_infos.json)与 [KILT 元数据](https://github.com/huggingface/datasets/blob/6af4d81c2f444848d6be66a0e3d646da405b9540/datasets/kilt_tasks/dataset_infos.json)中的文件大小和指纹。按同一问题编号查找，另比对问题和答案。没有给出答案的 KILT 测试文件不作为正文依据。
- 中文采用 [2020 年提交的项目说明](https://github.com/brightmart/nlp_chinese_corpus/tree/c5abad7995d66e0e8eedc97480fdd5422382f76d)中两个下载入口。检查原压缩包成员的时间、长度及解压后的摘要值，与所用镜像逐件比较。按原文件与行号核查选入标题和回答，逐步放宽格式差异，分开统计。成员日期不能作为不可修改的出版证明。
- 按原程序的清理规则核对人类答案。另取字母数字及汉字、忽略大小写、空白和标点再比一次。问题记录有可能还包括副标题或追问，分别看全文相等和归一化原题出现在主研究问题里的情况。只找到相似题目或同一编号，均不认定该份回答核查成功。无法比对时保留第一版较弱的年代依据，单列数量。
- 在全部版本、测试分区中给出按原档案逐层核查的数量。若一部分测试回答仍定位不到，再对同题完整正文核实的部分单列原有判别读数，不按子集调整阈值。正文与历史账号标识不外发，公布原始档案信息与匿名命中标记。

## 第二轮补查

首轮对照后，发现同题且同答案 6,887 份。剩下 517 份没有公开的 KILT 训练或验证记录，25 份题目相同但答案不同。查到 Sentence Transformers 在 [2021 年的嵌入训练数据](https://huggingface.co/datasets/sentence-transformers/embedding-training-data/tree/f0952284922903339c620681b8506e31884c63b4)里也保存了一份 ELI5 问答。先记下在历史提交看到的 Git LFS 文件指纹 `7c4ed405b8b3b69d1d15fed6bce99296afa106ccbd528eb49d53c5e734779ba2` 和长度 66,987,592 字节。下一步对全部 4,569 个英文样本重用原清理与忽略标点的条件，同时匹配题目和答案。原清单有编号，补充资料若无编号只作正文检查。第二轮单列，第一轮结果不改写。

## 第三份英文档案

第二轮完整的 325,475 个问答组合中，有 1,221 份与本研究的人类侧题目及答案对应，全部在首轮命中范围内。接下来增加 [2021 年 12 月 4 日的 ELI5-Category](https://github.com/CeleritasML/eli5c/tree/093eeaab7ab9fb382ad695335243e6ded893fb27/data_creation/dataset)。该档案时间窗较短，预计覆盖不全。对四个正式分区按相同问题、回答编号和内容复核。仍有未找到的项目时，再查同一项目已公开的预处理文件，保持编号及正文相符的要求。资料间可能同源，全部附加核查都只检验年代证据和测量敏感性。

## 按月存档的题头

按月记录中 595 条完整答案按编号相同且清理后相同。预处理前，只有 3 条的完整题目直接出现在研究问题中。确认 [ELI5-Category 的合并代码](https://github.com/CeleritasML/eli5c/blob/093eeaab7ab9fb382ad695335243e6ded893fb27/data_creation/merge_reddit_qa.py)在制作数据时删掉了题头标签。595 条中有 11 条答案未被其他方法确认。补报一个事后检查，只在标题开头删去一次 `ELI5` 或 `ELIF` 标签及紧邻的括号、空白、逗号或冒号，再重新看题目和完整回答是否同时命中。保留原读数。

## 2020 年的 Arrow 存档

追加检查前尚有 479 份英文答复没有在既定早期资料中同时核实题头和正文。由 Hugging Face 的[早期读入程序](https://github.com/huggingface/datasets/blob/6af4d81c2f444848d6be66a0e3d646da405b9540/src/datasets/arrow_reader.py)及[早期版本登记](https://github.com/huggingface/datasets/blob/5f4c6e830f603830117877b8990a0e65a2386aa6/datasets/eli5/dataset_infos.json)定位到公开缓存。已查阅元数据和 HTTP 对象版本信息，尚未查看任何回答的匹配情况。只取 `LFQA_reddit/1.0.0` 的数据说明与 `train_eli5`、`validation_eli5`、`test_eli5`，不取其他论坛。三个 Arrow 文件的 `Last-Modified` 均为 2020 年 6 月 12 日，服务给出的版本号依次为 1591973432823391、1591973484061149 和 1591973384196726。数据说明的版本号为 1592577575288155。

要求满足原有筛选和历史问题清单。核对记录行数，分别定位同一分区、问题编号和答复编号，沿用题头包含和完整回答清理后相同的规则，并报告弱化至仅字母数字及汉字时的差异。没有独立于较晚镜像的创作过程证据，能查到只说明这些文字在当时已有记录。以前各轮统计不回写。只公布文件指纹与匿名命中标记，不公开问题、回答正文或两种论坛编号。服务端旧对象的时间证据和本次下载的散列分别记录，本次散列不当成 2020 年的第三方签名。
