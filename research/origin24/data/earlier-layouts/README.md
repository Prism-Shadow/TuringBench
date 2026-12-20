# 较早的 ACL 演示和海报

[实验方案](../../LAYOUT_CHECK_PLAN.md) · [位置、重排和误报](../../PLACEMENTS.md) · [文件逐项署名与链接](publications.csv) · [处理记录](archive.json)

本目录用于学术研究。原始资料为 Association for Computational Linguistics 的 ACL Anthology 会议附件，© ACL 及对应作者，采用 [ACL 对 2016 年前资料的说明](https://aclanthology.org/faq/copyright/)和 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。本目录提供的衍生标注、几何图层和早期页面研究数据按同一许可发布。请保留文章对应的作者署名、来源、改动说明和使用条件，仅用于非商业目的。论文或会议作者没有参与本次再分析或为其结论背书。

- 每份原件的作者、题名和 PDF 附件可从 `publications.csv` 中的 `page_url` 打开。`article` 对应[官方目录快照](https://github.com/acl-org/acl-anthology/tree/072440a085d6f80b402585f1fa9f6f2b9f980d80/data/xml)，`year` 是原出版年份。`author` 是用第一作者目录名称分组的固定散列，不代表真实制作者一定是该人。`group` 区分文章。我们核对 CRC32 和获取字节的 SHA-256，按稿件、文件类型和页数筛选。
- 25 个 XML 和 56 个原始 PDF 的指纹与原始地址见[下载索引](../../sources/files.jsonl.gz)的 `earlier-layouts` 项。无正文或图像随本目录再分发。处理包括抽取位置、四舍五入、按规范化文字去掉文件内重复页、选择三块移动文字并对位置进行模拟，算法见[抽取程序](../../../../src/turingbench/origin/earlier_pages.py)。
- `slide-aesthetics.jsonl.gz` 有 35 份演示的 105 张内页。`all-slides.jsonl.gz` 有这些文件中符合条件的全部 1,359 张内页，包含上述 105 张。`poster.jsonl.gz` 另有 16 份单页海报。每行一页，`page` 从 1 开始，`case` 识别页面。不同附件类型的分数不相加。早期材料不参加模型参数拟合或校准。
- `moving`、`fixed` 和 `figures` 依次为三块待放文字、固定文字和图像包围框的列表。每个框按左、上、宽、高排列，单位为页面宽高的比例。`font` 是各移动块最大字号占页高的比例，`aspect` 是页宽除以页高。没有保存文字、字体名、单字坐标或任何绘制对象。
- 对照[视觉重排](../../../../src/turingbench/origin/conference_design.py)的每款模型输出两次，`mode` 记录顺序，`code` 保存三组横纵格点编号。将回答还原到三块文字原来的次序后再计算重叠、层级等读数。十项模型只在[较晚档案](../conference/)中拟合。
