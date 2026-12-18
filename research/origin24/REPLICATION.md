# 独立目录复算记录

用 Python 3.12.13、NumPy 2.5.5 和 SciPy 1.18.1，已逐项复算 153 / 153 项统计分析，共 **545 个结果文件**。289 个文件的 SHA-256 完全相同。另外 256 个文件逐项比较通过，最大数值绝对差为 7.105e-15。

[逐文件记录](results/replication.json)存放发布版和复算版的两个摘要及最大绝对差。统计程序在独立的离线目录执行，每项启动前移除相应输出，再从发布的输入重建。各项用原版中间表，避免前一项的舍入差异传入后一项。汇总时再次从落盘文件计算摘要、比较内容并核对运行记录。

JSON 的对象键、数组长度、类型和非浮点值必须一致。CSV 比较字段和行序，整数和标签逐字一致。浮点数以及 CSV 显式小数或科学计数法允许绝对或相对容差 1e-8。字节不同的文件可能仅有序列化或舍入差别。**本项检验公开统计的可计算性。** 它未独立收集原始材料、重新生成全部作品、训练模型或核实作者。相同代码可能重现相同错误。

## 如何核对

按[运行说明](REPRODUCE.md)准备 Python 环境。使用新的输出目录。

```sh
python -m turingbench.origin.replicate --output ../origin24-check
python -m turingbench.origin.replay_audit ../origin24-check
```

表内的文件数只统计复算目标。最后一列为该项所有文件的最大数值绝对差。分析名可以作为 `replicate` 的参数单独运行。

| 分析 | 程序 | 文件数 | 字节相同 | 逐项相符但字节不同 | 最大差 |
|---|---|---:|---:|---:|---:|
| `pairing` | [audit](../../src/turingbench/origin/audit.py) | 1 | 1 | 0 | 0 |
| `chronology` | [lineage](../../src/turingbench/origin/lineage.py) | 2 | 2 | 0 | 0 |
| `templates` | [template_history](../../src/turingbench/origin/template_history.py) | 1 | 1 | 0 | 0 |
| `papers` | [abstract_history](../../src/turingbench/origin/abstract_history.py) | 1 | 0 | 1 | 6.939e-18 |
| `books` | [book_history](../../src/turingbench/origin/book_history.py) | 1 | 1 | 0 | 0 |
| `qa-history` | [qa_history](../../src/turingbench/origin/qa_history.py) | 1 | 0 | 1 | 1.388e-17 |
| `qa-additional` | [qa_more](../../src/turingbench/origin/qa_more.py) | 1 | 0 | 1 | 1.388e-17 |
| `qa-cache` | [qa_cache](../../src/turingbench/origin/qa_cache.py) | 1 | 0 | 1 | 1.388e-17 |
| `page-history` | [page_history](../../src/turingbench/origin/page_history.py) | 1 | 1 | 0 | 0 |
| `period` | [period](../../src/turingbench/origin/period.py) | 3 | 3 | 0 | 0 |
| `period-scores` | [period_eval](../../src/turingbench/origin/period_eval.py) | 1 | 0 | 1 | 5.421e-19 |
| `early-links` | [early_links](../../src/turingbench/origin/early_links.py) | 1 | 1 | 0 | 0 |
| `linked-scores` | [early_links](../../src/turingbench/origin/early_links.py) | 1 | 0 | 1 | 3.469e-18 |
| `historical-outcomes` | [historical_outcomes](../../src/turingbench/origin/historical_outcomes.py) | 4 | 4 | 0 | 0 |
| `archive-selection` | [archive_set](../../src/turingbench/origin/archive_set.py) | 1 | 1 | 0 | 0 |
| `archive-supervision` | [archive_supervision](../../src/turingbench/origin/archive_supervision.py) | 1 | 1 | 0 | 0 |
| `archive-reader` | [archive_study](../../src/turingbench/origin/archive_study.py) | 14 | 3 | 11 | 1.11e-15 |
| `cue-transfer` | [cue_transfer](../../src/turingbench/origin/cue_transfer.py) | 37 | 37 | 0 | 0 |
| `counts` | [counts_study](../../src/turingbench/origin/counts_study.py) | 55 | 0 | 55 | 1.776e-15 |
| `explanation-stability` | [why_study](../../src/turingbench/origin/why_study.py) | 1 | 1 | 0 | 0 |
| `vintage` | [vintage](../../src/turingbench/origin/vintage.py) | 1 | 0 | 1 | 2.776e-17 |
| `chinese-history` | [copy_review](../../src/turingbench/origin/copy_review.py) | 1 | 1 | 0 | 0 |
| `copy-checks` | [copy_review](../../src/turingbench/origin/copy_review.py) | 1 | 0 | 1 | 6.939e-18 |
| `quality` | [compare](../../src/turingbench/origin/compare.py) | 4 | 4 | 0 | 0 |
| `anchor-review` | [anchor_review](../../src/turingbench/origin/anchor_review.py) | 4 | 4 | 0 | 0 |
| `translation-ratings` | [translation_study](../../src/turingbench/origin/translation_study.py) | 1 | 1 | 0 | 0 |
| `translation-scores` | [translation_study](../../src/turingbench/origin/translation_study.py) | 1 | 0 | 1 | 5.551e-17 |
| `translation-spacing` | [news_space](../../src/turingbench/origin/news_space.py) | 1 | 0 | 1 | 1.11e-16 |
| `scope` | [study_scope](../../src/turingbench/origin/study_scope.py) | 1 | 1 | 0 | 0 |
| `cross` | [benchmark](../../src/turingbench/origin/benchmark.py) | 62 | 2 | 60 | 8.882e-16 |
| `text` | [direct_benchmark](../../src/turingbench/origin/direct_benchmark.py) | 26 | 2 | 24 | 4.441e-16 |
| `length` | [short_study](../../src/turingbench/origin/short_study.py) | 13 | 0 | 13 | 2.22e-16 |
| `peers` | [peers](../../src/turingbench/origin/peers.py) | 1 | 1 | 0 | 0 |
| `peer-review` | [peer_review](../../src/turingbench/origin/peer_review.py) | 1 | 1 | 0 | 0 |
| `bands` | [bands](../../src/turingbench/origin/bands.py) | 31 | 25 | 6 | 2.22e-16 |
| `languages` | [language_study](../../src/turingbench/origin/language_study.py) | 2 | 1 | 1 | 1.665e-16 |
| `routing` | [automatic](../../src/turingbench/origin/automatic.py) | 1 | 0 | 1 | 1.388e-17 |
| `collisions` | [collisions](../../src/turingbench/origin/collisions.py) | 1 | 1 | 0 | 0 |
| `groups` | [groupcheck](../../src/turingbench/origin/groupcheck.py) | 31 | 31 | 0 | 0 |
| `uncertainty` | [reliability](../../src/turingbench/origin/reliability.py) | 1 | 0 | 1 | 1.11e-16 |
| `evidence` | [influence](../../src/turingbench/origin/influence.py) | 1 | 1 | 0 | 0 |
| `cue-probe` | [cue_probe](../../src/turingbench/origin/cue_probe.py) | 1 | 1 | 0 | 0 |
| `readers` | [human_ratings](../../src/turingbench/origin/human_ratings.py) | 1 | 1 | 0 | 0 |
| `fed` | [fed_ratings](../../src/turingbench/origin/fed_ratings.py) | 1 | 0 | 1 | 4.441e-16 |
| `boundary` | [boundary_study](../../src/turingbench/origin/boundary_study.py) | 1 | 1 | 0 | 0 |
| `boundary-lengths` | [boundary_lengths](../../src/turingbench/origin/boundary_lengths.py) | 1 | 1 | 0 | 0 |
| `boundary-stories` | [boundary_story](../../src/turingbench/origin/boundary_story.py) | 1 | 1 | 0 | 0 |
| `story-location` | [story_location](../../src/turingbench/origin/story_location.py) | 2 | 2 | 0 | 0 |
| `dialogue` | [dialogue](../../src/turingbench/origin/dialogue.py) | 1 | 1 | 0 | 0 |
| `photo-ratings` | [photo_review](../../src/turingbench/origin/photo_review.py) | 1 | 1 | 0 | 0 |
| `photo-origin` | [photo_review](../../src/turingbench/origin/photo_review.py) | 1 | 0 | 1 | 5.551e-17 |
| `preferences` | [preferences](../../src/turingbench/origin/preferences.py) | 3 | 3 | 0 | 0 |
| `transfer` | [transfer](../../src/turingbench/origin/transfer.py) | 1 | 0 | 1 | 5.551e-17 |
| `coauthor` | [coauthor_eval](../../src/turingbench/origin/coauthor_eval.py) | 1 | 1 | 0 | 0 |
| `runtime` | [portability](../../src/turingbench/origin/portability.py) | 1 | 1 | 0 | 0 |
| `news-detail` | [public_review](../../src/turingbench/origin/public_review.py) | 1 | 1 | 0 | 0 |
| `news-markers` | [news_detail](../../src/turingbench/origin/news_detail.py) | 1 | 0 | 1 | 5.551e-17 |
| `revisions` | [draft_study](../../src/turingbench/origin/draft_study.py) | 1 | 0 | 1 | 2.776e-17 |
| `revision-values` | [revision_values](../../src/turingbench/origin/revision_values.py) | 1 | 0 | 1 | 2.776e-17 |
| `visual` | [vision_study](../../src/turingbench/origin/vision_study.py) | 2 | 1 | 1 | 5.551e-17 |
| `actions` | [agent_study](../../src/turingbench/origin/agent_study.py) | 2 | 1 | 1 | 5.551e-17 |
| `turn-prompts` | [turn_prompt](../../src/turingbench/origin/turn_prompt.py) | 1 | 1 | 0 | 0 |
| `choice-order` | [order_study](../../src/turingbench/origin/order_study.py) | 1 | 0 | 1 | 4.441e-16 |
| `conference` | [conference_eval](../../src/turingbench/origin/conference_eval.py) | 2 | 2 | 0 | 0 |
| `page-detail` | [page_detail](../../src/turingbench/origin/page_detail.py) | 1 | 1 | 0 | 0 |
| `photos` | [photo_guard_eval](../../src/turingbench/origin/photo_guard_eval.py) | 6 | 4 | 2 | 5.551e-17 |
| `photo-reference` | [photo_ranks](../../src/turingbench/origin/photo_ranks.py) | 1 | 1 | 0 | 0 |
| `photo-ranks` | [photo_ranks](../../src/turingbench/origin/photo_ranks.py) | 1 | 1 | 0 | 0 |
| `challenge` | [challenge_eval](../../src/turingbench/origin/challenge_eval.py) | 3 | 2 | 1 | 1.388e-17 |
| `consistency` | [consistency](../../src/turingbench/origin/consistency.py) | 2 | 2 | 0 | 0 |
| `common-directions` | [common_directions](../../src/turingbench/origin/common_directions.py) | 3 | 3 | 0 | 0 |
| `screening` | [screening](../../src/turingbench/origin/screening.py) | 2 | 2 | 0 | 0 |
| `briefs` | [briefs](../../src/turingbench/origin/briefs.py) | 1 | 1 | 0 | 0 |
| `grounded` | [grounded_review](../../src/turingbench/origin/grounded_review.py) | 1 | 1 | 0 | 0 |
| `code-extra` | [extra_tests](../../src/turingbench/origin/extra_tests.py) | 1 | 1 | 0 | 0 |
| `code-isolation` | [isolate_calls](../../src/turingbench/origin/isolate_calls.py) | 1 | 1 | 0 | 0 |
| `code-grid` | [extra_grid](../../src/turingbench/origin/extra_grid.py) | 1 | 1 | 0 | 0 |
| `graphics` | [graphic_study](../../src/turingbench/origin/graphic_study.py) | 1 | 0 | 1 | 2.776e-17 |
| `new-text` | [transfer_review](../../src/turingbench/origin/transfer_review.py) | 16 | 0 | 16 | 1.11e-16 |
| `matched-review` | [matched](../../src/turingbench/origin/matched.py) | 2 | 1 | 1 | 3.331e-16 |
| `matched-counts` | [matched](../../src/turingbench/origin/matched.py) | 2 | 2 | 0 | 0 |
| `shift-review` | [score_shift](../../src/turingbench/origin/score_shift.py) | 1 | 0 | 1 | 8.882e-16 |
| `shift-counts` | [score_shift](../../src/turingbench/origin/score_shift.py) | 1 | 0 | 1 | 6.661e-16 |
| `alerts` | [alert_study](../../src/turingbench/origin/alert_study.py) | 1 | 0 | 1 | 2.776e-16 |
| `selection` | [selection_bounds](../../src/turingbench/origin/selection_bounds.py) | 1 | 0 | 1 | 3.331e-16 |
| `group-alerts` | [group_alerts](../../src/turingbench/origin/group_alerts.py) | 1 | 1 | 0 | 0 |
| `link-access` | [link_study](../../src/turingbench/origin/link_study.py) | 1 | 1 | 0 | 0 |
| `leads` | [lead_study](../../src/turingbench/origin/lead_study.py) | 2 | 1 | 1 | 5.551e-17 |
| `shift` | [generator_shift](../../src/turingbench/origin/generator_shift.py) | 1 | 0 | 1 | 4.441e-16 |
| `overlap` | [overlap](../../src/turingbench/origin/overlap.py) | 1 | 0 | 1 | 2.776e-17 |
| `service` | [service_study](../../src/turingbench/origin/service_study.py) | 1 | 0 | 1 | 1.11e-16 |
| `service-trace` | [service_trace](../../src/turingbench/origin/service_trace.py) | 1 | 0 | 1 | 5.551e-17 |
| `form` | [form_study](../../src/turingbench/origin/form_study.py) | 1 | 0 | 1 | 5.551e-17 |
| `catalogue` | [catalogue_study](../../src/turingbench/origin/catalogue_study.py) | 1 | 1 | 0 | 0 |
| `writers` | [writer_study](../../src/turingbench/origin/writer_study.py) | 1 | 0 | 1 | 4.163e-17 |
| `writer-phrases` | [writer_echo](../../src/turingbench/origin/writer_echo.py) | 1 | 1 | 0 | 0 |
| `length-budget` | [budget](../../src/turingbench/origin/budget.py) | 1 | 0 | 1 | 5.551e-17 |
| `ending` | [ending_study](../../src/turingbench/origin/ending_study.py) | 1 | 0 | 1 | 1.11e-16 |
| `word-checks` | [word_study](../../src/turingbench/origin/word_study.py) | 1 | 1 | 0 | 0 |
| `cinema` | [cinema](../../src/turingbench/origin/cinema.py) | 3 | 3 | 0 | 0 |
| `learner` | [learner_study](../../src/turingbench/origin/learner_study.py) | 1 | 1 | 0 | 0 |
| `wordplay` | [puns_study](../../src/turingbench/origin/puns_study.py) | 1 | 1 | 0 | 0 |
| `pun-selection` | [pun_selection](../../src/turingbench/origin/pun_selection.py) | 1 | 1 | 0 | 0 |
| `indirect` | [indirect_study](../../src/turingbench/origin/indirect_study.py) | 1 | 1 | 0 | 0 |
| `support` | [support_human](../../src/turingbench/origin/support_human.py) | 1 | 1 | 0 | 0 |
| `support-choices` | [support_choice](../../src/turingbench/origin/support_choice.py) | 1 | 1 | 0 | 0 |
| `typicality` | [typical_fit](../../src/turingbench/origin/typical_fit.py) | 67 | 67 | 0 | 0 |
| `typical-transfer` | [typical_study](../../src/turingbench/origin/typical_study.py) | 1 | 1 | 0 | 0 |
| `typical-limits` | [typical_limits](../../src/turingbench/origin/typical_limits.py) | 1 | 1 | 0 | 0 |
| `referents-baseline` | [referent_study](../../src/turingbench/origin/referent_study.py) | 1 | 1 | 0 | 0 |
| `referents` | [referent_study](../../src/turingbench/origin/referent_study.py) | 1 | 0 | 1 | 3.331e-16 |
| `counts-alerts` | [counts_alerts](../../src/turingbench/origin/counts_alerts.py) | 1 | 0 | 1 | 2.109e-15 |
| `counts-devices` | [counts_devices](../../src/turingbench/origin/counts_devices.py) | 1 | 1 | 0 | 0 |
| `placements-fit` | [layout_fit](../../src/turingbench/origin/layout_fit.py) | 1 | 0 | 1 | 1.776e-15 |
| `placements-later` | [layout_study](../../src/turingbench/origin/layout_study.py) | 1 | 0 | 1 | 5.551e-17 |
| `placements-earlier` | [layout_study](../../src/turingbench/origin/layout_study.py) | 1 | 0 | 1 | 8.327e-17 |
| `meetings-history` | [meeting_study](../../src/turingbench/origin/meeting_study.py) | 1 | 1 | 0 | 0 |
| `meetings` | [meeting_study](../../src/turingbench/origin/meeting_study.py) | 1 | 1 | 0 | 0 |
| `verse-control` | [verse_control](../../src/turingbench/origin/verse_control.py) | 1 | 1 | 0 | 0 |
| `verse-history` | [verse_study](../../src/turingbench/origin/verse_study.py) | 1 | 1 | 0 | 0 |
| `verse` | [verse_study](../../src/turingbench/origin/verse_study.py) | 1 | 1 | 0 | 0 |
| `verse-fit` | [verse_fit](../../src/turingbench/origin/verse_fit.py) | 2 | 0 | 2 | 7.105e-15 |
| `arithmetic-history` | [sum_study](../../src/turingbench/origin/sum_study.py) | 1 | 1 | 0 | 0 |
| `arithmetic` | [sum_study](../../src/turingbench/origin/sum_study.py) | 1 | 1 | 0 | 0 |
| `twins` | [twin_study](../../src/turingbench/origin/twin_study.py) | 1 | 0 | 1 | 4.441e-16 |
| `choices-baseline` | [choice_study](../../src/turingbench/origin/choice_study.py) | 1 | 1 | 0 | 0 |
| `choices` | [choice_study](../../src/turingbench/origin/choice_study.py) | 1 | 1 | 0 | 0 |
| `chorale-boundaries` | [chorale_boundaries](../../src/turingbench/origin/chorale_boundaries.py) | 1 | 1 | 0 | 0 |
| `chorale-measures` | [chorale_measure](../../src/turingbench/origin/chorale_measure.py) | 1 | 1 | 0 | 0 |
| `chorale` | [chorale_study](../../src/turingbench/origin/chorale_study.py) | 2 | 2 | 0 | 0 |
| `webpage-baseline` | [gaze_study](../../src/turingbench/origin/gaze_study.py) | 1 | 1 | 0 | 0 |
| `webpage-gaze` | [gaze_study](../../src/turingbench/origin/gaze_study.py) | 1 | 1 | 0 | 0 |
| `poster-votes` | [poster_preference](../../src/turingbench/origin/poster_preference.py) | 1 | 0 | 1 | 2.22e-16 |
| `poster-review` | [poster_judges](../../src/turingbench/origin/poster_judges.py) | 1 | 0 | 1 | 1.665e-16 |
| `genres` | [genres_study](../../src/turingbench/origin/genres_study.py) | 1 | 1 | 0 | 0 |
| `technical` | [technical_study](../../src/turingbench/origin/technical_study.py) | 1 | 1 | 0 | 0 |
| `movie-published` | [movie_study](../../src/turingbench/origin/movie_study.py) | 1 | 1 | 0 | 0 |
| `movie-continuous` | [movie_reuse](../../src/turingbench/origin/movie_reuse.py) | 1 | 1 | 0 | 0 |
| `movie-controlled` | [movie_study](../../src/turingbench/origin/movie_study.py) | 1 | 1 | 0 | 0 |
| `movie-detector` | [movie_detector](../../src/turingbench/origin/movie_detector.py) | 1 | 0 | 1 | 2.22e-16 |
| `chart-readers` | [chart_choice_study](../../src/turingbench/origin/chart_choice_study.py) | 1 | 1 | 0 | 0 |
| `team-gaps` | [team_gaps](../../src/turingbench/origin/team_gaps.py) | 1 | 1 | 0 | 0 |
| `teams` | [team_study](../../src/turingbench/origin/team_study.py) | 1 | 1 | 0 | 0 |
| `team-detection` | [team_study](../../src/turingbench/origin/team_study.py) | 1 | 1 | 0 | 0 |
| `news` | [public_review](../../src/turingbench/origin/public_review.py) | 1 | 0 | 1 | 8.327e-17 |
| `edits` | [public_review](../../src/turingbench/origin/public_review.py) | 1 | 0 | 1 | 5.551e-17 |
| `voice` | [voice_study](../../src/turingbench/origin/voice_study.py) | 1 | 0 | 1 | 1.11e-16 |
| `audio` | [audio_study](../../src/turingbench/origin/audio_study.py) | 1 | 1 | 0 | 0 |
| `passages` | [passage_study](../../src/turingbench/origin/passage_study.py) | 14 | 0 | 14 | 5.551e-17 |
| `passage-edits` | [passage_external](../../src/turingbench/origin/passage_external.py) | 1 | 1 | 0 | 0 |
| `passage-news` | [passage_external](../../src/turingbench/origin/passage_external.py) | 1 | 0 | 1 | 5.551e-17 |
| `agreement` | [agreement](../../src/turingbench/origin/agreement.py) | 1 | 0 | 1 | 1.388e-17 |
| `training-contrast` | [supervision_study](../../src/turingbench/origin/supervision_study.py) | 1 | 0 | 1 | 1.11e-15 |
