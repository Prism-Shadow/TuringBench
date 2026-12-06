# 散文候选 essay-next-001：来源、共同条件与审核

2026-12-06 更新。本批补齐 **20 篇具名作品候选、7 个作者组**，其中 4 篇当代报刊作品、16 篇历史散文。20 篇均已取得所选页面的完整正文、记录快照与正文哈希、实测篇幅，并整理时代与素材。**17 篇可作技术试生成，3 篇因阅读试题命中暂缓；已收到 1 位评审覆盖全部 20 篇的整体选样反馈，正式接受数仍为 0。** 这不是 100 篇完成的评测集，也不计入 public-001 的 49 张卡片或原创 1200 题。

[打开离线查阅页](index.html) · [下载 Excel 可读 CSV](catalog.csv) · [采集核验回执](../../../validation/essay-curation-001.json) · [判别器实验](../../../validation/essay-discriminator/README.md)

网页含作者与来源，用于协调者选样，不是盲测页面。需下载仓库后用浏览器打开 HTML；GitHub 文件页只展示源码。

## 逐篇入口

| 作品 | 作者 | 时代层 / 划分 | 正文字数 | AI 篇幅 | 状态 | 任务 |
| --- | --- | --- | ---: | --- | --- | --- |
| [初夏·田野](https://www.chinawriter.com.cn/n1/2020/0505/c404018-31697392.html) | 沈书枝 | contemporary / test | 3076 | 2769—3383 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-chuxia-tianye/prompt.md) |
| [拱宸桥边](https://www.chinawriter.com.cn/n1/2020/1104/c404018-31917760.html) | 陆春祥 | contemporary / train | 1422 | 1280—1564 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-gongchen-qiaobian/prompt.md) |
| [薄如蝉翼](https://www.chinawriter.com.cn/n1/2022/0308/c419959-32369995.html) | 朱以撒 | contemporary / test | 4675 | 4208—5142 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-boru-chanyi/prompt.md) |
| [鸟栖于河湾](https://www.chinawriter.com.cn/n1/2020/0108/c419003-31540316.html) | 傅菲 | contemporary / validation | 4285 | 3857—4713 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-niaoqi-hewan/prompt.md) |
| [航船中的文明](https://zh.wikisource.org/wiki/%E8%88%AA%E8%88%B9%E4%B8%AD%E7%9A%84%E6%96%87%E6%98%8E) | 朱自清 | historical / test | 1273 | 1146—1400 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-zhu-hangchuan/prompt.md) |
| [旅行杂记](https://zh.wikisource.org/wiki/%E6%97%85%E8%A1%8C%E9%9B%9C%E8%A8%98) | 朱自清 | historical / test | 3955 | 3560—4350 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-zhu-lvxing/prompt.md) |
| [南京](https://zh.wikisource.org/wiki/%E5%8D%97%E4%BA%AC) | 朱自清 | historical / test | 2773 | 2496—3050 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-zhu-nanjing/prompt.md) |
| [吃的](https://zh.wikisource.org/wiki/%E5%80%AB%E6%95%A6%E9%9B%9C%E8%A8%98/%E5%90%83%E7%9A%84) | 朱自清 | historical / test | 2496 | 2247—2745 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-zhu-chide/prompt.md) |
| [公园](https://zh.wikisource.org/wiki/%E5%80%AB%E6%95%A6%E9%9B%9C%E8%A8%98/%E5%85%AC%E5%9C%92) | 朱自清 | historical / test | 3556 | 3201—3911 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-zhu-gongyuan/prompt.md) |
| [潭柘寺戒坛寺](https://zh.wikisource.org/wiki/%E6%BD%AD%E6%9F%98%E5%AF%BA%E6%88%92%E5%A3%87%E5%AF%BA) | 朱自清 | historical / test | 2141 | 1927—2355 | 暂缓：试题命中 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-zhu-tanzhe/prompt.md) |
| [城里的吴山](https://zh.wikisource.org/wiki/%E5%9F%8E%E8%A3%A1%E7%9A%84%E5%90%B3%E5%B1%B1) | 郁达夫 | historical / validation | 1366 | 1230—1502 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-yu-wushan/prompt.md) |
| [雕刻家刘开渠](https://zh.wikisource.org/wiki/%E9%9B%95%E5%88%BB%E5%AE%B6%E5%8A%89%E9%96%8B%E6%B8%A0) | 郁达夫 | historical / validation | 1474 | 1327—1621 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-yu-liukaiqu/prompt.md) |
| [记曾孟朴先生](https://zh.wikisource.org/wiki/%E8%A8%98%E6%9B%BE%E5%AD%9F%E6%A8%B8%E5%85%88%E7%94%9F) | 郁达夫 | historical / validation | 1985 | 1787—2183 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-yu-zengmengpu/prompt.md) |
| [追怀洪雪帆先生](https://zh.wikisource.org/wiki/%E8%BF%BD%E6%87%B7%E6%B4%AA%E9%9B%AA%E5%B8%86%E5%85%88%E7%94%9F) | 郁达夫 | historical / validation | 2219 | 1998—2440 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-yu-hongxuefan/prompt.md) |
| [送王余杞去黄山](https://zh.wikisource.org/wiki/%E9%80%81%E7%8E%8B%E4%BD%99%E6%9D%9E%E5%8E%BB%E9%BB%83%E5%B1%B1) | 郁达夫 | historical / validation | 865 | 779—951 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-yu-wangyuqi/prompt.md) |
| [雪夜](https://zh.wikisource.org/wiki/%E9%9B%AA%E5%A4%9C_%28%E9%83%81%E9%81%94%E5%A4%AB%29) | 郁达夫 | historical / validation | 2682 | 2414—2950 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-yu-xuye/prompt.md) |
| [失眠之夜](https://zh.wikisource.org/wiki/%E5%A4%B1%E7%9C%A0%E4%B9%8B%E5%A4%9C) | 萧红 | historical / train | 1473 | 1326—1620 | 暂缓：试题命中 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-xiao-shimian/prompt.md) |
| [初冬](https://zh.wikisource.org/wiki/%E5%88%9D%E5%86%AC) | 萧红 | historical / train | 1221 | 1099—1343 | 暂缓：试题命中 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-xiao-chudong/prompt.md) |
| [来信](https://zh.wikisource.org/wiki/%E6%9D%A5%E4%BF%A1) | 萧红 | historical / train | 621 | 559—683 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-xiao-laixin/prompt.md) |
| [夏夜](https://zh.wikisource.org/wiki/%E5%A4%8F%E5%A4%9C_%28%E8%95%AD%E7%B4%85%29) | 萧红 | historical / train | 1514 | 1363—1665 | 可试生成，待人审 | [提示词](../../../02_questions/writing/personal-essay/public/essay-next-xiao-xiaye-real/prompt.md) |

## 已核验和待核验

一位实际评审在聊天中确认看完全部 20 篇，反馈为“质量好、此前不熟悉、素材公平”。[匿名定性记录](qualitative-reviews/essay-qualitative-001.json) 绑定本批正文与任务版本；原话及范围确认仅保存在私有回执。未提供数值评分、逐篇引文或真假投票，不补造这些字段。这个人的不熟悉反馈不会消除三篇作品已有的试题命中事实。

来源卡保留冻结时的审核状态和校验值；后续反馈另行关联，以本页与查阅页的汇总显示当前进展。

素材提取保留 20 次真实模型响应及回执，随后由助手逐项修订，并校验支撑引文确实存在。初次提取可能有引文不匹配、年代或语义错误，原始输出没有覆盖。引文能定位只证明出处，不证明解释充分或任务公平；这一步不是独立人工审查。

已排除《背影》《落花生》等明显名篇；《潭柘寺戒坛寺》《失眠之夜》《初冬》因具体试题命中暂缓。《南京》的检索结果有同题误匹配，打开后实际为其他文章，未据此判定该篇被收录。检索未命中不代表作品无人读过或模型未见。历史散文占多数、作者集中，仍需扩充当代作者与独立来源。

同作者所有作品固定在一个划分；时代分层报告。篇幅在生成前冻结为原文正文字数的 ±10%，NFC 后用 `str.isalnum()` 计文字与数字，不计标点、空白、标题和署名。双方统一简体与换行，不现代化改写真人文章。

每题明确叙述年代、回忆年代、视角及中性素材。私人记忆作为写作设定；未知年份和未经独立核验的事实明确标注，不要求 AI 猜隐含史实。反推任务不是原作者接到过的命题，独立审核仍需检查公平性。

正文缓存位于忽略目录。公开卡片只发布链接、元数据与自行整理的任务；整篇原文的再分发使用条件、纸本完整性和作品级质量尚待逐项复核。

## 实际审核入口

```powershell
python -m pip install -e ".[curation]"
python scripts/essay_corpus.py check --cache outputs/essay-next-001
python scripts/build_essay_review.py private/essay-review-NEW.html --cache outputs/essay-next-001 --reviewer reviewer-01
```

打开生成的 HTML，可以对照原文和共同条件，填写质量、熟悉度、时代/篇幅/素材公平性、出处、引文、理由与保留建议；支持草稿导入导出和部分完成提交。请实际读者自己填写。已在聊天中明确确认范围的整体反馈无需重复填表；如需补充逐项证据，可继续使用表单。网页含原文，只用于本地审核，不随公开仓库上传。下载的审核 JSON 可这样导入：

```powershell
python scripts/essay_corpus.py review-import private/received-review.json private/intake-NEW.json --cache outputs/essay-next-001
```

更正文件保留替代关系，一个人的多份导出仍只算一位评审。程序不会把单份意见升级为独立共识，也不会修改旧盲测记录。

新 checkout 先按 `record-index.json` 逐项执行 `essay_corpus.py fetch ID outputs/essay-next-001`，获取的正文须匹配冻结哈希；网站变化会拒收，不能擅自更新哈希。匿名任务可用 `essay_corpus.py export ID outputs/input-NEW.json` 导出。操作流程封装在 [采集与审核 Skill](../../../.agents/skills/turingbench-curation/SKILL.md)。
