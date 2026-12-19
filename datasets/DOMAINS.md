# 领域和分区

数字均为对数。点击领域可查看数据文件，点击英文标识可查看字段。文本和图表是测量表中可公开原件的子集。[导出与评分](README.md) · [机器可读目录](catalog.json)

## 主研究测量表（features）

| 领域 | ID | 类别 | train | dev | cal | test | external | 合计 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [浏览器探索](../research/origin24/data/browser-exploration.jsonl.gz) | [browser-exploration](../research/origin24/data/schema/browser-exploration.json) | behavior | 4,905 | 863 | 1,205 | 1,227 | 0 | 8,200 |
| [桌面工作流](../research/origin24/data/desktop-workflow.jsonl.gz) | [desktop-workflow](../research/origin24/data/schema/desktop-workflow.json) | behavior | 1,765 | 376 | 425 | 401 | 0 | 2,967 |
| [操作纠错](../research/origin24/data/error-recovery.jsonl.gz) | [error-recovery](../research/origin24/data/schema/error-recovery.json) | behavior | 5,243 | 890 | 1,312 | 1,326 | 0 | 8,771 |
| [游戏协作](../research/origin24/data/game-cooperation.jsonl.gz) | [game-cooperation](../research/origin24/data/schema/game-cooperation.json) | behavior | 181 | 30 | 35 | 40 | 0 | 286 |
| [游戏探索](../research/origin24/data/game-exploration.jsonl.gz) | [game-exploration](../research/origin24/data/schema/game-exploration.json) | behavior | 368 | 48 | 128 | 96 | 0 | 640 |
| [交互节奏](../research/origin24/data/interaction-pace.jsonl.gz) | [interaction-pace](../research/origin24/data/schema/interaction-pace.json) | behavior | 5,206 | 883 | 1,303 | 1,323 | 0 | 8,715 |
| [接梗与幽默](../research/origin24/data/banter.jsonl.gz) | [banter](../research/origin24/data/schema/banter.json) | social | 2,053 | 387 | 763 | 701 | 0 | 3,904 |
| [上下文承接](../research/origin24/data/context-recall.jsonl.gz) | [context-recall](../research/origin24/data/schema/context-recall.json) | social | 1,597 | 266 | 421 | 441 | 0 | 2,725 |
| [分歧与拒绝](../research/origin24/data/disagreement.jsonl.gz) | [disagreement](../research/origin24/data/schema/disagreement.json) | social | 2,955 | 477 | 707 | 715 | 0 | 4,854 |
| [情绪回应](../research/origin24/data/empathy.jsonl.gz) | [empathy](../research/origin24/data/schema/empathy.json) | social | 2,985 | 506 | 576 | 831 | 0 | 4,898 |
| [主动说话](../research/origin24/data/proactive-speaking.jsonl.gz) | [proactive-speaking](../research/origin24/data/schema/proactive-speaking.json) | social | 1,162 | 201 | 299 | 198 | 0 | 1,860 |
| [知道何时沉默](../research/origin24/data/restraint.jsonl.gz) | [restraint](../research/origin24/data/schema/restraint.json) | social | 4,247 | 772 | 1,144 | 809 | 0 | 6,972 |
| [数据图表](../research/origin24/data/data-viz.jsonl.gz) | [data-viz](../research/origin24/data/schema/data-viz.json) | visual | 128 | 25 | 47 | 54 | 52 | 306 |
| [视频成片](../research/origin24/data/finished-video.jsonl.gz) | [finished-video](../research/origin24/data/schema/finished-video.json) | visual | 149 | 43 | 37 | 71 | 659 | 959 |
| [海报与信息设计](../research/origin24/data/poster.jsonl.gz) | [poster](../research/origin24/data/schema/poster.json) | visual | 555 | 108 | 151 | 128 | 0 | 942 |
| [PPT 审美](../research/origin24/data/slide-aesthetics.jsonl.gz) | [slide-aesthetics](../research/origin24/data/schema/slide-aesthetics.json) | visual | 266 | 37 | 65 | 58 | 0 | 426 |
| [视频分镜](../research/origin24/data/storyboard.jsonl.gz) | [storyboard](../research/origin24/data/schema/storyboard.json) | visual | 604 | 109 | 177 | 279 | 12 | 1,181 |
| [网页界面](../research/origin24/data/web-ui.jsonl.gz) | [web-ui](../research/origin24/data/schema/web-ui.json) | visual | 130 | 14 | 42 | 32 | 0 | 218 |
| [算法与架构文档](../research/origin24/data/architecture.jsonl.gz) | [architecture](../research/origin24/data/schema/architecture.json) | writing | 1,863 | 283 | 443 | 478 | 0 | 3,067 |
| [品牌与产品文案](../research/origin24/data/copywriting.jsonl.gz) | [copywriting](../research/origin24/data/schema/copywriting.json) | writing | 2,186 | 379 | 515 | 518 | 0 | 3,598 |
| [小说叙事](../research/origin24/data/fiction.jsonl.gz) | [fiction](../research/origin24/data/schema/fiction.json) | writing | 2,699 | 533 | 528 | 906 | 0 | 4,666 |
| [翻译与本地化](../research/origin24/data/localization.jsonl.gz) | [localization](../research/origin24/data/schema/localization.json) | writing | 1,934 | 438 | 554 | 623 | 0 | 3,549 |
| [生活随笔](../research/origin24/data/personal-essay.jsonl.gz) | [personal-essay](../research/origin24/data/schema/personal-essay.json) | writing | 1,759 | 375 | 478 | 430 | 0 | 3,042 |
| [科技博客](../research/origin24/data/technical-blog.jsonl.gz) | [technical-blog](../research/origin24/data/schema/technical-blog.json) | writing | 1,444 | 109 | 319 | 412 | 231 | 2,515 |
| [学术摘要](../research/origin24/data/abstract.jsonl.gz) | [abstract](../research/origin24/data/schema/abstract.json) | extension | 846 | 135 | 232 | 191 | 0 | 1,404 |
| [开放问答](../research/origin24/data/open-qa.jsonl.gz) | [open-qa](../research/origin24/data/schema/open-qa.json) | extension | 4,421 | 761 | 1,158 | 1,089 | 0 | 7,429 |
| [照片](../research/origin24/data/photo.jsonl.gz) | [photo](../research/origin24/data/schema/photo.json) | extension | 3,009 | 504 | 746 | 741 | 0 | 5,000 |
| [微型图像](../research/origin24/data/photo-32.jsonl.gz) | [photo-32](../research/origin24/data/schema/photo-32.json) | extension | 34,024 | 5,781 | 8,886 | 9,962 | 0 | 58,653 |
| [Python 编程](../research/origin24/data/python.jsonl.gz) | [python](../research/origin24/data/schema/python.json) | extension | 531 | 102 | 133 | 146 | 159 | 1,071 |
| [语音](../research/origin24/data/speech.jsonl.gz) | [speech](../research/origin24/data/schema/speech.json) | extension | 2,580 | 742 | 742 | 5,370 | 0 | 9,434 |
| 30 域 | | | 91,795 | 16,177 | 23,571 | 29,596 | 1,113 | 162,252 |

## 另六种英文体裁（genres）

| 领域 | ID | 类别 | train | dev | cal | test | external | 合计 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [书籍梗概](../research/origin24/data/genres/books.jsonl.gz) | [books](../research/origin24/data/genres/books.json) | genres | 946 | 139 | 186 | 205 | 0 | 1,476 |
| [英语新闻](../research/origin24/data/genres/news.jsonl.gz) | [news](../research/origin24/data/genres/news.json) | genres | 938 | 165 | 242 | 264 | 0 | 1,609 |
| [英语诗歌](../research/origin24/data/genres/poetry.jsonl.gz) | [poetry](../research/origin24/data/genres/poetry.json) | genres | 877 | 133 | 296 | 264 | 0 | 1,570 |
| [食谱做法](../research/origin24/data/genres/recipes.jsonl.gz) | [recipes](../research/origin24/data/genres/recipes.json) | genres | 296 | 45 | 66 | 72 | 0 | 479 |
| [英语论坛帖](../research/origin24/data/genres/reddit.jsonl.gz) | [reddit](../research/origin24/data/genres/reddit.json) | genres | 874 | 140 | 226 | 282 | 0 | 1,522 |
| [电影评论](../research/origin24/data/genres/reviews.jsonl.gz) | [reviews](../research/origin24/data/genres/reviews.json) | genres | 442 | 82 | 102 | 135 | 0 | 761 |
| 6 域 | | | 4,373 | 704 | 1,118 | 1,222 | 0 | 7,417 |

## 公开文本（text）

| 领域 | ID | 类别 | train | dev | cal | test | external | 合计 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [小说叙事](../research/origin24/data/readable/fiction.jsonl.gz) | [fiction](../research/origin24/data/readable/README.md) | writing | 960 | 334 | 245 | 237 | 0 | 1,776 |
| [科技博客](../research/origin24/data/readable/technical.jsonl.gz) | [technical-blog](../research/origin24/data/readable/README.md) | writing | 651 | 34 | 82 | 151 | 0 | 918 |
| [算法与架构文档](../research/origin24/data/readable/technical.jsonl.gz) | [architecture](../research/origin24/data/readable/README.md) | writing | 901 | 165 | 200 | 219 | 0 | 1,485 |
| 3 域 | | | 2,512 | 533 | 527 | 607 | 0 | 4,179 |

## 公开图表（charts）

| 领域 | ID | 类别 | train | dev | cal | test | external | 合计 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [数据图表](../research/origin24/data/readable/charts.jsonl) | [data-viz](../research/origin24/data/readable/README.md) | visual | 0 | 0 | 0 | 0 | 21 | 21 |
| 1 域 | | | 0 | 0 | 0 | 0 | 21 | 21 |
