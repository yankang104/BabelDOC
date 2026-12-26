# 63 项选页核对记录 · r1142

专项提交 `626a663` 的源码、测试与核对记录已并入 `handoff/translation-20261226`。请按[统一修复清单](https://github.com/yankang104/BabelDOC/blob/handoff/translation-20261226/HANDOFF.md) 的 T 编号协作。下文中的第 11 项对应 S11，其余类推。另见[七篇整篇诊断记录](full05.md)。

[逐项索引](cases-reviewed.csv) 按旧图册编号排列。`old_paragraph` 是原定位，`current_paragraphs` 为本轮重分段后的位置。每篇的调用号独立计数，行号为该请求内的 JSON `id`，可从 0 开始。上下文行可能被多项引用。

## 实测结论与适用范围

- r1142 选页运行覆盖 7 篇 33 页，`deepseek-v4.1-flash` 真实调用 119 次，本地回显 0 次，请求错误 0 次。63 项关联 109 条收发记录，按文档、调用号及行号去重后有 92 条。
- 原检查点中 62 项的原症状本轮未复现。第 11 项的两组算法步骤仍合并。20 项另有标注，含 13 项图号边界、2 项疑似断词和 5 项其他核对位置，编号有重合。标注数不能当成错译数。第 36 项译意经人工确认正确。
- 选页实测原生模块 SHA-256 为 `2d8df48b6cfceccce774fe547ef31a7ff6dd1b3e9b365a20b219d5c4f4d77a56`。专项提交 `626a663` 对应的重编译模块 SHA-256 为 `8d041b6f548a9750028685349ecd42853359151ef091b4138af77e3d222ab3e9`，下文测试仅对应当时的专项源码，尚无该编译产物的同版整篇实测。原始 25 项入口检查和其他 134 页整篇运行使用各自的编号及统计范围，不能合并计数。

| 文档 | 原文页码（从 1 开始） | 真实调用 | 原 PDF SHA-256 前 16 位 |
| --- | --- | ---: | --- |
| 01 | 3, 8 | 7 | `07bbab5cf420b32e` |
| 02 | 2 | 2 | `db8debc671a97356` |
| 03 | 3, 4, 6, 8, 9 | 25 | `32358dbbb88f8691` |
| 04 | 13 | 2 | `8cbbaa95942b45c0` |
| 05 | 1, 2, 5, 6, 7 | 16 | `8efd98d9190cdfed` |
| 06 | 2, 3, 4, 5, 6, 7, 8 | 25 | `2fd6b0b753eb936c` |
| 07 | 2, 4, 5, 6, 9, 11, 12, 13, 19, 20, 21, 26 | 42 | `8078dd3a8782b91c` |

## 首先复现第 11 项与第 7 项

1. **第 11 项，04 第 13 页，原 P3。** 分段后有 P3 至 P17。P9、P14 各把两条独立物理行放在一个 `algorithm_step` 中。调用 1 行 5 的输入中第二步以 `</f> Sample normalization value` 接在第一步后，调用 2 行 1 为 `</f>Define training sample as`。模型返回的两组步骤各用分号连接，成品没有恢复分行。合并早于模型请求。检查 `rust/pipeline_stages/src/stages/paragraph_finder/algorithm.rs` 的 `classify`、`split` 和 `Continuation` 分支。控制行后大写首行能成为新步骤，连续的另一条大写指令可能被追加为续行。先区分换行续写和独立步骤，保留缩进、上下标及字形。检查原样保护的 7 个 `algorithm_code` 分段中是否混入自然语言指令，尤其是 Normalize 行。不要把这 7 段全计为丢失。用第 59、60 项的两组各 7 行做回归，并核查整篇报告中另一个算法 2 的五行漏译。
2. **第 7 项，03 第 6 页 P3。** 本次没有选第 5 页。整篇 `full05` 的同一段中，首句含 721 的译文完整。两轮的原生扩展不同，需在同一构建下复测。以 `Due to numerical convergence` 开头、以 `721 fibre configurations.` 结束的一句在识别阶段存在，未在该轮请求中找到，成品仍为英文。调用 10 行 0 从下一句 `Only successfully simulated cases` 开始，有正常中文返回。先对照单选第 6 页、连选第 5 至 6 页以及整篇，再判断选页策略与缺陷的边界。检查 `translation/passage.rs` 的 `plan_passage_at_selection_edges` 及上层选页逻辑。保留真实跨页句两端按译入语语序调整的能力。

## 字符保全与标签范围

- **第 2 项，01 第 8 页 P8，调用 4 行 1。** 原件与识别文本为 `CNN_Model`，请求为 `CNN Model`，返回为 `CNN模型`。`translation/ordinary.rs` 中 `readable_prose` 主动把部分英文词间的下划线替换为空格。先复核该函数及对应测试，保留原文符号，避免用全局清洗破坏标识符。
- **第 5、6 项，03 第 3 页 P8、P19。** 请求中出现 `Dif-ferential` 和 `machine-learn-ing`。PDF 的结构信息含软连字符 `/ActualText <FEFF00AD>`，可见字形也可能解码为普通短横。逐个核对断行位置、结构信息和真实字符，保留复合词原有的连字符。第 7 项也有断词，第 8、9 项属疑似，尚未逐字符定性。
- **第 36 项，06 第 5 页 P8，调用 15 行 2。** `plain text` 段的 `Fig. 4` 共用链接 37。内容索引 7 为普通 `StyledSourceText`，8 为 `literal_reference=true` 的句点，9 是合成空格，10 为本页 `Formula` 27。注册表中 8082 对应 `[8,9)`，8083 对应 `[10,11)`。输入和返回如下，两次保留的内容相同。

```xml
<style id='4008011'>Fig</style><f id="8082">.</f> <f id="8083">4</f>
<style id='4008011'>图</style><f id="8082">.</f> <f id="8083">4</f>
```

`stages/styles_and_formulas.rs` 的 `run_styles` 调用 `linked_numeric_source`，逐字判断链接内的数字和标点。即使是相同链接，保留属性改变时也会切开。`translation/ordinary.rs` 的 `paragraph_parts` 对保留文字和行内公式都可生成 `<f>`。单看请求无法倒推识别标签。第 18、27、28、30、36、37、41、42、45、46、49、53、57 项合计可定位 25 个此类句点，均原样返回。先核对语义边界，不能自动删除句点或锁死可翻译的文字。第 49 项还需单看 `</f>at` 的词距。

- **第 63 项，07 第 26 页 P4，调用 40 行 1。** 成品图注中的三次项在样式阶段为本页 `Formula` 15，注册范围 `[27,28)`，收发均为 `<f id="11287">ku^(3)</f>`。同条中的 `<f id="11290">Ex.^(+)</f>` 也完整返回。另一处线性 `ku` 属于样式文本，保留该区别。`continues_previous` 明确标为续接的公式片段共用同一标签，公式前后普通文字不能一并锁定。
- **独立公式和行内图形。** 检查 `stages/layout_parser/numbered_formulas.rs`、`stages/styles_and_formulas/inline_graphics.rs` 和 `translation/math_context.rs`。独立公式与式号应原位保留，核对输入时区分公式本体、正文引用和行内原件。行内对象没有可靠文本时可使用 U+FFFC，占位符只提供位置和 ID。请对照原图与回填图验证对象保全。06 的本次单独核验匹配 1,335 次蒙版绘制，21 个独立公式与编号区域未见像素差异，范围仅限所选页面。

## 如何复查

以下路径仅适用于原验收环境。获准的接手者可另取离线证据包，解压后打开 `图片导航.html`。原工作区 `output/真实模型验收/r1142-63/` 保存了本地证据。打开 `63项彩色实拍.html` 连续查看原 PDF、真实发送、真实返回和译后截图，展开每项可查看同批上下文。`彩色实拍/36-标签范围.png` 另有按字形标出的标签范围。`63项实测索引.json` 存页码映射和追踪信息。对照 `NN/run.json` 的 `attempt_start` 筛选 `NN/calls.jsonl`，然后用调用号 `n` 和行 `id` 定位输入和返回。按 `run.json` 中的阶段路径检查识别、分段、样式、翻译和排版。`registry/inline_formula_ids.sqlite3` 的 `occurrences` 使用从 0 开始的页、段位置和左闭右开的内容索引。原始论文、截图、日志、配置和二进制留在本地。

专项提交 `626a663` 的构建环境为 Windows GNU 目标。Rust 测试命令如下。

```sh
cargo test --target x86_64-pc-windows-gnu --offline --locked --manifest-path rust/Cargo.toml -p babeldoc-pipeline-stages --lib
```

Rust 333 项通过，Python 桥接层检查及 release 构建通过。使用当时的 release 扩展运行 `tests/test_math_context.py` 和 `tests/test_scientific_layout.py`，48 项通过，另有 23 个子测试通过。`tests/test_translation_layout.py` 选取本次变动相关的 18 项，全部通过，另有 26 个子测试通过，未运行其中其余 71 项。选取表达式见 [测试清单](#测试清单)。单测无法代替同版完整 PDF 的真实模型与排版验收。

### 测试清单

编译统一分支并确认 Python 加载新生成的 release 扩展后，执行以下命令复现选测。

```sh
python -m pytest -q tests/test_translation_layout.py -k "test_equation_intro_at_page_turn_requires_unfinished_prose_and_a_nearby_display or test_context_that_drops_prose_but_keeps_its_formula_retries_only_that_item or test_context_with_invented_quantity_keeps_the_valid_cross_page_sentence or test_formula_only_page_retries_joined_sentence_without_repeating_context or test_cross_page_measurement_retry_preserves_owners_and_caches_corrected_passage or test_cross_page_reordered_formulas_use_first_reply_and_replay_original_glyphs or test_damaged_cross_page_marker_reports_its_id_and_original_fragment or test_mixed_lists_preserve_order_and_font_across_columns or test_rejected_body_passage_stays_joined_and_reports_both_pages or test_repair_only_rejected_output_and_reuse_valid_neighbors or test_missing_glossary_term_retries_only_the_incomplete_paragraph_with_visible_numbers or test_repeated_inline_values_keep_distinct_ids_in_batch_and_ordinary_llm_requests or test_condition_repair_and_cache_preserve_signs_when_clauses_move or test_complex_copy_repair_keeps_the_original_marker_and_cache_key or test_corrected_quantity_echo_is_not_kept_in_successful_cache_entries or test_cross_page_copy_repair_keeps_expression_with_its_sentence_only or test_missing_measurement_after_one_repair_preserves_source or test_missing_link_after_one_repair_replays_source_and_link"
```
