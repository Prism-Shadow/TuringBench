# 四声部听辨室的数据与许可

[音乐研究](../CHORALES.md)　·　[方法与追加检查](../CHORALES_PLAN.md)　·　[下载离线听辨页](listen.html)

本目录收录截取、量化并转写的曲谱片段和测量结果。**其中包含非商业、署名、相同方式共享的数字谱本改编内容。** 研究整理者按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 提供本目录中的合编、改编谱例与相应离线汇编。原生成曲和汇总数据保留各自的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权。本目录内的数据不随仓库程序改用 Apache 许可。各档案提供者没有参与评分或认可本研究的判定。

## 出处

- **历史曲谱**。Johann Sebastian Bach 曲集，数字本 © 2009 Craig Stuart Sapp，[*A Digital Edition of 370 J. S. Bach Chorales*](https://github.com/craigsapp/bach-370-chorales/tree/a7bbe606798babc370983eed6cb094852042bbba)。[2021 年版本的署名与许可](https://github.com/craigsapp/bach-370-chorales/blob/a7bbe606798babc370983eed6cb094852042bbba/LICENSE.txt)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。采用版本号定位，不展开反复，三十二分格取每对第一格，四轨改按从高至低排列，合并同音，省去歌词和力度，截取 96 格并统计。源谱中的乐段或延长记号只在历史标记表中摘要保留。
- **KS_Chorus**。Omar Peracha，[*JS Fake Chorales*](https://arxiv.org/abs/2107.10388)，2021。[首批快照](https://github.com/omarperacha/js-fakes/tree/76b4c29e154920d91200fb9f22b91a9b45cd1174)与[包含扩展曲的快照](https://github.com/omarperacha/js-fakes/tree/68b476d5b265e579d87c74a68f2160f26007fa56)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。MIDI 转为十六分格，截取相同长度。原首批 500 首的逐曲回答只保留票数和正确数，不含个人信息。
- **Coconet**。Yusong Wu、Josh Gardner、Ethan Manilow、Ian Simon、Curtis Hawthorne、Jesse Engel，[*The Chamber Ensemble Generator*](https://arxiv.org/abs/2209.14458)，2022。[CocoChorales](https://magenta.tensorflow.org/datasets/cocochorales)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。采用测试分片的音符和速度记录，将 4 毫秒的帧时间折回十六分音符网格，再截取同样长度。没有使用音频合成参数或实录。

## 文件约定

| 文件 | 内容 |
|---|---|
| [bach.jsonl.gz](bach.jsonl.gz) | `bach-364` 对应 `kern/chor364.krn`。370 条，其中 301 条有片段 |
| [ks.jsonl.gz](ks.jsonl.gz) | `ks-011` 对应 `midi/11.mid`。500 条，其中 489 条有片段。`votes` 由 0 至 5 级和合计七行组成，每行依次是回答数、认出生成曲的票数 |
| [extension.jsonl.gz](extension.jsonl.gz) | 同样编号规则，对应 `jsf-extended` 的 MIDI。700 条，其中 684 条有片段 |
| [coco.jsonl.gz](coco.jsonl.gz) | 24,000 条。编号取自 `midi_file`，另存分片、轨道编号、配器、速度。原始起点到最近网格的最大距离为 `max_error_3750` 除以 3,750 格 |
| [coverage.json](coverage.json) | 入组和排除。`meter` 为非全程四四拍，`rest` 为无符合条件的无休止片段 |
| [measurements.csv](measurements.csv) | 每片一行。`group` 旋律组，`fold` 从 0 开始的留出折。八项计数中 `_n` 为分子，`_of` 为分母。`range` 以半音计，其余按分子除以分母得比率 |
| [predictions.csv](predictions.csv) | 两次拟合的留出估计。`_omit` 为剔除最大旋律组并重新拟合，剔除片段在这两列为空 |
| [summary.json](summary.json) | `all` 为主比较，`omit_largest` 为去掉最大旋律组后的复算。`models` 给出每折标准化和参数，`ranking` 的键依次为训练模型和评估模型。`interval` 是逐项区间，`family_interval` 是同时区间 |
| [historical-flags.json](historical-flags.json) | 14 处原谱标记，`slot` 是片段内的格号，`grid` 是原谱的格号，`voices` 为声部编号，都从零起 |
| [boundary-check.json](boundary-check.json) | 移除长停留、整八度及以上跳进后的读数，另列只计一至二半音平移 |
| [listen.html](listen.html) | 全部合格片段与本机合成、读谱、核查程序。直接用支持 gzip 流解压的浏览器打开，无需上传 |

所有片段的 `satb` 为四条由高至低的 MIDI 音高序列，每条 96 格，每格一个十六分音符。`start` 是从整曲开头计的零基起点格。排除行保留编号和原因，不含音高。没有把本页新试听行为计入历史听辨票数。

原始文件的地址、时间、字节数和 SHA-256 在[来源清单](../sources/files.jsonl.gz)的 `chorale` 记录下。转写和复算方法见[研究结果末节](../CHORALES.md#复算)。
