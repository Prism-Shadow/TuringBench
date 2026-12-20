# 四份新作者散文材料：研究候选，待人工审核

这一集合服务于 Q v2 内容检查验证，不自动加入正式题库。四位作者与此前 `essay-next-001` 的作者组无重合；每篇共同要求在新稿生成前冻结。年代、篇幅按真人正文确定，来源作者、题名、URL、真人全文不进入生成器或内容检查器的模型输入。

| 真人作品 | 作者 / 原刊 | 原文字数 | 匿名任务与来源卡 |
| --- | --- | --- | --- |
| [行走苍南](https://www.chinawriter.com.cn/n1/2020/0822/c404018-31832844.html) | 鲍尔吉·原野 / 人民日报，2020 | 1843 | [任务](items/quality-fresh-bao-cangnan/prompt.md) · [来源卡](items/quality-fresh-bao-cangnan/record.json) |
| [大水过境](https://www.chinawriter.com.cn/n1/2020/0719/c404018-31788613.html) | 周华诚 / 文学报，2020（网页日期，原报期未另核） | 1459 | [任务](items/quality-fresh-zhou-dashui/prompt.md) · [来源卡](items/quality-fresh-zhou-dashui/record.json) |
| [有一束光](https://www.chinawriter.com.cn/n1/2018/0512/c404018-29984323.html) | 苏沧桑 / 人民日报海外版，2018 | 2488 | [任务](items/quality-fresh-su-guang/prompt.md) · [来源卡](items/quality-fresh-su-guang/record.json) |
| [外婆（《怀念》的完整首篇）](https://www.chinawriter.com.cn/n1/2020/0113/c430549-31546575.html) | 胡竹峰 / 芒种2019年第8期，网页2020 | 1931 | [任务](items/quality-fresh-hu-waipo/prompt.md) · [来源卡](items/quality-fresh-hu-waipo/record.json) |

字数为简体 NFC 正文的 `str.isalnum()` 计数，不含标题署名；上下限为原作 ±10%。《外婆》按完整分篇采样，不把组文三篇都计入，也不把一篇拆成多个独立样本。原作署名、原刊与年代支持真人创作来源，不代表已独立核实文中每件私事。

公开卡保存原网页与正文哈希、段落范围、每条素材所据段落、搜索记录和匿名要求；真人全文不再分发，私有缓存仅用于本机审阅。反推要求由助手编写，原作质量、熟悉度和素材公平性三项均待人审，正式接受数仍为 0。

搜索未命中同篇阅读题不等于评审一定不熟悉。另两篇暂缓：《在河西走廊聆听》命中[阅读训练课程目录](https://www.hbzyz.org/4690.html)，《苍穹驿站》命中[阅读题页面](https://zy.21cnjy.com/23551269)。完整记录见 [index.json](index.json)。未下载训练题包。

采集冻结脚本：`scripts/prepare_quality_fresh.py`，从本机原网页缓存 `.end_article p` 提取已记录的完整正文范围，保留原始字节哈希。既有来源卡不覆盖；页面内容变化时需要另建采集版本，而不是悄悄更新旧哈希。

验证结果与局限见 [Q v2 报告](../../../../validation/essay-quality-002/README.md)。
