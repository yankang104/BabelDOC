# 翻译修复提交与验收记录

后续已对五张历史问题截图完成重新评价，并继续修复同页图形公式跨栏回填，详见 [五张问题截图的复评与修复](visible-issue-reassessment-2026-12-29.md)。下文保留 G2 提交时的验收边界。

## 交付范围

本次提交保存已完成离线验收的 G2 集成源码、配套回归测试及词表许可，供审阅和后续安装验收。提交代码不代表发布或项目结项。

本轮恢复修复共涉及 16 个生产文件。为保持提交内容与已验收构建一致，同时纳入此前未提交的解析、翻译、排版及并发处理改进，合计 39 个源码、配置、许可和测试文件，另附本记录。所有生产文件均与已验收源码包逐字节核对一致，四份 Python 测试与执行记录中的摘要一致。

未纳入构建产物、PDF、模型回包、请求账本、缓存或账号配置。Zotero 服务端的三份独立工作区改动未纳入本次提交。

## 根因与处理

|问题|发生阶段|本轮处理|
|---|---|---|
|历史断言从 118/119 回退到 62/119|送模型前的段落分类|恢复跨文本框连续列表识别及列表身份赋值。结合区域、相邻关系、编号顺序、正文起点、缩进和行距判断，书签标题参与章节识别。|
|保护编号改变正文或标题身份|段落分类与公式保护的交接|通过 `NumberedPrefix` 独立表达编号保护，保留段落原有身份。|
|段首编号移入正文、编号后句点丢失|请求保护范围及回包还原|保持编号在段首，衔接外置句点规则。受损项进入已有局部补译流程。|
|同批文献题名文字互换后写入缓存|回包还原与成功缓存之间|使用同批题名的双向词义证据识别冲突，只补译冲突条目。持续错误时保留原文、报告页码并阻止错误缓存。|
|有明确语义依据的中文题名调序被拒收|题名标记还原|根据明确的工具、结果和对称比较关系允许有限调序，证据不足时沿用原序要求。|

生产规则依据结构、布局和词义生效，未按某篇论文、作者、页码或文献编号设置修复分支。

## 文件归属与作用

以下路径均相对仓库根目录。此前部门改进与本轮恢复修复合并后，以本次提交的完整文件为交付单位。

|文件|交付作用|
|---|---|
|`babeldoc/format/pdf/high_level.py`|将各页书签标题传入段落识别。|
|`pyproject.toml`|将词表、许可纳入打包和构建缓存键。|
|`rust/ir/schema.dsl.rs`|定义独立编号保护及未解决内容的透传原因。|
|`rust/ir/src/generated.rs`|同步生成的 IR 类型。|
|`rust/parser_core/src/fonts.rs`|保留已有字体映射修复及单测。|
|`rust/parser_core/src/lib.rs`|保留已有解析进度及取消处理。|
|`rust/parser_core/src/page_access.rs`|保留已有按页加载期间的取消处理。|
|`rust/parser_core/src/projection.rs`|保留已有字形投影回归覆盖。|
|`rust/pipeline_stages/src/shared/unicode.rs`|提供组合否定符号的复用能力。|
|`rust/pipeline_stages/src/stages/paragraph_finder.rs`|接入标题识别、编号保护及既有字间距改进。|
|`rust/pipeline_stages/src/stages/paragraph_finder/lists.rs`|恢复通用列表识别并分离编号保护。|
|`rust/pipeline_stages/src/stages/paragraph_finder/spacing.rs`|保留已有孤立字母间距处理。|
|`rust/pipeline_stages/src/stages/paragraph_finder_inputs.rs`|承载各页书签标题集合。|
|`rust/pipeline_stages/src/stages/styles_and_formulas.rs`|衔接编号、相邻符号及已有公式保护改进。|
|`rust/pipeline_stages/src/stages/typesetting.rs`|保留已参与同源验收的排版改进及单测。|
|`rust/pipeline_stages/src/translation/author_names.rs`|保留已有作者及标题识别处理。|
|`rust/pipeline_stages/src/translation/formula_text.rs`|保留已有公式文字还原处理。|
|`rust/pipeline_stages/src/translation/llm_only.rs`|组织独立句请求、固定公式图注和题名提示。|
|`rust/pipeline_stages/src/translation/ordinary.rs`|还原段首编号，组织题名归属及调序规则。|
|`rust/pipeline_stages/src/translation/paragraph_helpers.rs`|保留已有句界及缩写识别处理。|
|`rust/pipeline_stages/src/translation/passage.rs`|保留独立句及跨页续句的分配规则。|
|`rust/pipeline_stages/src/translation/reference.rs`|提取题名并导出词义分析模块。|
|`rust/pipeline_stages/src/translation/reference/title.rs`|新增同批题名冲突及有限调序分析和单测。|
|`rust/pipeline_stages/src/translation/reference/en_zh.tsv`|内嵌 20,435 条 ECDICT 英汉词目，首次使用时加载。|
|`rust/pipeline_stages/src/translation/reference/ECDICT-LICENSE.txt`|记录词表来源、原始摘要和 MIT 许可。|
|`rust/pipeline_stages/tests/reference.rs`|覆盖参考文献题名边界。|
|`rust/pipeline_stages/tests/translation_format.rs`|覆盖编号、公式、题名及请求格式。|
|`rust/py_bridge/src/callbacks/mod.rs`|在构造取消异常前释放时间记录锁，并覆盖该行为。|
|`rust/py_bridge/src/pipeline_runner.rs`|将未解决公式和题名计入质量报告。|
|`rust/py_bridge/src/production_stages.rs`|将 Python 书签标题转换到 Rust 段落配置。|
|`rust/py_bridge/src/translation/llm_only.rs`|保留独立句调度和局部补译，加入题名冲突补译。|
|`rust/py_bridge/src/translation/llm_only/passage.rs`|保留跨页归属、缺句恢复及独立句缓存处理。|
|`rust/py_bridge/src/translation/ordinary.rs`|衔接受损正文、编号和题名字段还原。|
|`rust/py_bridge/src/translation/paragraph_output.rs`|保留已有译文内容差异处理。|
|`rust/py_bridge/src/translation_service.rs`|补译沿用共享请求并发管理。|
|`tests/test_inline_formula_tags.py`|覆盖独立请求及公式标记行为。|
|`tests/test_math_context.py`|覆盖数学上下文、跨页归属及独立句行为。|
|`tests/test_translation_layout.py`|覆盖排版、缺句、局部补译和成功部分缓存。|
|`tests/test_translation_styles.py`|覆盖样式、独立请求和受损参考文献补译。|

## 已执行的验收

|验收范围|实际结果|
|---|---|
|Rust 流水线、桥接及翻译格式|486、66、60 项通过，共 612 项。提交前再次复跑，结果一致。|
|历史原断言|118/119，与初始基线一致。回退新增的 56 项失败恢复，原先通过的 62 项保留。|
|原独立场景|18/18，Windows wheel 解包后也为 18/18。|
|同源场景|36/36，原审核脚本核对 567 份阶段记录和 143 个原件及成品页，检出异常为 0。|
|翻译排版全文件|126 项、260 子项通过。|
|相关样式及数学上下文|51 项、23 子项通过。|
|108 页模拟及缓存回放|247 段、45 书签，冷请求 441 次、补译成功 196 次，回放命中 245 次、新请求 0 次。|
|用户原例第 8 页长段和第 9 页续段|当前 wheel 引擎使用 13 条完全匹配的真实存档请求和回包恢复中文，两段分别有 407、66 个可见汉字，人工核对 15 项语义及公式。|
|wheel 上的定向回归|13 项、29 子项通过，覆盖跨页、跨栏、缺句、否定、公式归属及失败缓存。|
|提交前复核|源码包与工作区生产文件一致，测试摘要与执行记录一致，`git diff --check` 通过。|

以上验收存在重叠，不累加为独立功能数。本轮恢复修复未修改原历史断言。排版测试文件 SHA-256 保持 `81cf097259d2bad66a65bf19c8e1ced981e18a2734d76f45c647dfbb91cfb9f3`。

提交前桥接复跑曾因隔离环境缺少 `LINK_ROOT` 而链接中断，补齐后又因缺少 `PYTHONHOME` 在嵌入式 Python 初始化时退出。恢复两项环境变量后，66 项桥接测试通过，随后 60 项格式测试通过。未因此修改生产源码。对应记录保留为 `bridgeG2Commit.log`、`bridgeG2CommitRetry.log`、`bridgeG2CommitVerified.log`、`formatG2Commit.log`，486 项记录为 `pkgG2Commit.log`。

## 仍未关闭的问题

- 历史断言中的 `single_tasks_aligned` 仍失败。其与 `single_tasks_current_rule` 输入及坐标相同而要求相反分类，初始基线已有该失败。
- 用户原例整篇离线回放最终还有 34 项未完成，缺少完全匹配的存档回包，不能计为整篇通过。原旧成品当次失败仍缺与其摘要绑定的完整过程记录，原始根因尚未闭环。
- 108 页模拟中有 17 页含模拟器故意插入的异常文字，不能凭像素一致宣称这些页语义全部正确。
- 题名词义与句式覆盖有限，无法识别所有互换。词表体积及首次加载成本尚未进行真实在线测速。
- 未安装到 Zotero、未替换原附件、未重跑整批真实论文的在线翻译，未发布或宣告项目放行。

## 构建与证据标识

本地隔离证据位于 `build/math-replay-1228/parallel/round9/00-recovery/`，该目录与产物未纳入 Git。完整记录包括 `G2-修复与验收.md`、逐项 CSV、`source-F.json`、`source-G2.json`、各次执行日志和 `song-owner-acceptance/`。中间失败记录予以保留。

|对象|SHA-256|
|---|---|
|隔离扩展|`c16591f753adf33832b169724ad0588523541c203b8dc663c3b5d18bd417f7cb`|
|Windows wheel|`47553dc60c226d78b45d5677c71877c1612ee6f4efac10c6d57e8acad16f2c36`|
|wheel 内扩展|`a9af973d56bbdc2cb946a329dfb49113550c2c668a7838747b64af8862084725`|
|源码包|`2e1da5016adc3cfb928241984959803d7f00763642f57ab67e2395fd8f8631ed`|
