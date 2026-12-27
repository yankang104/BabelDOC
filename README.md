# BabelDOC (YK)

YK 翻译链路的 **Rust + Python 学术 PDF 解析、翻译编排与排版引擎**。负责将原始 PDF 解析为类型化中间表示（IR），识别版面、段落、公式、表格与样式，在送译前本地保护数学与学术对象，调度批量翻译与容错补译，并通过后台并发草排、统一字号与字体子集化写出保真度更高的单语及双语 PDF。

**0.8.2+yk.18**　[引擎发布包](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.18) · [下载 Zotero PDF2zh (YK)](https://github.com/yankang104/zotero-pdf2zh/releases/latest) · [源码构建说明](docs/DEVELOPMENT.zh.md) · [安装与升级](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/installation.md) · [反馈问题](https://github.com/yankang104/zotero-pdf2zh/issues)

![YK 双语排版示例，由本地模拟接口提供译文，左侧为原文，右侧为译文。](docs/images/yk-bilingual.png)

*YK 双语排版示例（由本地模拟接口提供译文，左侧为原文，右侧为译文）。*

---

## 本仓负责哪些能力

### 1. 学术公式与数学符号保真
- **行内公式与独立公式分离处理**：行内公式作为完整保护标记 `<f id="...">原值</f>` 随所在段落送译，模型可读到原表达式上下文而不会改写公式；独立公式保留在原页位置，不发送给模型；图片及其他未译元素保持原位。
- **裁剪分数线随公式移动**：解析并保留附带裁剪路径的独立分数线及其可见范围，译文重排时随公式一起移动，原有部分可见横线保持可见范围、隐藏线仍保持隐藏。
- **缺映射等号识别与可复制修复**：解析 Type1C 匿名字形与双横杠轮廓，排除存在斜线等叠印的复合符号；写出 PDF 时为确认的等号写入 `ActualText`，并在单一编码用途一致的缺映射字体上按需生成页内 `ToUnicode` 副本。
- **分行与换行保真**：依据符号可见范围与绘制顺序修正相邻两行公式中方括号和根号的归属；排版时将紧邻的变量或大写缩写与数字下标成组换行（如避免 `LP` 与下标分离）。

### 2. 结构理解、跨页连贯与本地保护
- **跨页与跨栏整句翻译**：合并识别出的跨页或跨栏连续句子成完整段落送译，再按原页面/栏位空间、公式和链接位置分配回原版面。
- **本地对象保护与数学上下文**：发送前在本地保护公式、数值与单位、化学式、引用和缩写，并向模型提供只读的关联独立公式与变量定义上下文；结合学科与标题语境引导术语一致；按字体属性识别局部粗体和斜体；作者栏走独立轻量翻译路径。
- **参考文献与表格协作**：支持配套服务端传入的参考文献分条目上下文（`REFERENCE_ENTRY_LAYOUT`）；原生 Rust 路径在表格译文溢出时安全回退保留原字形，并记录到质量报告。

### 3. 批处理容错与乱序并发草排
- **逐段配对与局部补译**：批量译文按段落编号配对，先在本地恢复可确定的空格样式和独立数值，再对编号缺失、公式/数值校验失败或术语漏译的段落单独补译一次，同批已通过校验的段落完整保留。
- **特定 HTTP 400 自动恢复**（[rust_translation_service.py](babeldoc/rust_translation_service.py)）：
  1. 服务端返回泛化参数错误（HTTP 400）且响应头未指定重试策略或等待时间时，引擎原样重发该批一次；
  2. 整批仍被拒或服务明确报告输入过长时，改按已识别的独立段落各补译一次（不拆分句子）；
  3. 补译仍被拒的段落保留原文、不阻断后续批次，并计入最终质量报告的待核对段落数与页码；鉴权失败、额度不足和明确配置错误仍立即中止。
  （重发与补译可能产生模型计费。）
- **乱序并发草排与统一字号**：每批译文验收通过后立即进入后台草排线程并发测宽与断行；全文翻译完成后复用草排结果，按分区排版配置（`typography`）统一字号与两端对齐，缩短翻译结束到成稿的等待时间。

### 4. 文档完整性保持
- 修复常见异常 PDF（空页、空 xref、多段流 Filter、MediaBox），并保留原页面裁剪框（CropBox）。
- 迁移原 PDF 书签目录（TOC），保留原有外部与内部超链接，并为可定位的图表和文献引用自动补充页内跳转（[pdf_links.py](babeldoc/format/pdf/pdf_links.py)）。
- 支持分卷解析/索引与最终合并、扫描件检测与 OCR 兜底、按需输出单语/双语（左右对照或交替页）/无水印 PDF，并输出包含已译与待核对统计的质量摘要。

---

## 处理流水线与模块结构

引擎通过 Python 调度 + Rust 原生扩展（PyO3 `abi3-py311`）串联 13 个核心阶段：

```text
预处理修复与链接捕获 ──> Rust PDF 解析 (Parser IR) ──> 扫描件检测 ──> 版面识别与遮挡过滤
  ──> 表格识别 ──> 段落重组 ──> 样式与公式识别 ──> 自动术语提取（可选）
  ──> 批量翻译 + 乱序后台草排 ──> 最终排版与统一字号 ──> 字体映射
  ──> Rust 绘制指令生成 ──> 字体子集化与写出 PDF ──> 书签迁移、链接回写与质量报告
```

- **Python 入口与服务桥**：[babeldoc/format/pdf/high_level.py](babeldoc/format/pdf/high_level.py)、[babeldoc/rust_translation_service.py](babeldoc/rust_translation_service.py)、[babeldoc/format/pdf/pdf_links.py](babeldoc/format/pdf/pdf_links.py)
- **Rust 工作区**（`rust/` 下 8 个 crate）：
  - [rust/parser_core](rust/parser_core)：PDF 对象/内容流解析、匿名字形与等号轮廓识别
  - [rust/ir](rust/ir) / [rust/ir_codegen](rust/ir_codegen)：各阶段类型化中间表示定义与生成
  - [rust/pipeline_stages](rust/pipeline_stages)：版面、段落、样式与公式、翻译格式/分批/回填、排版核心算法
  - [rust/font_core](rust/font_core) / [rust/rtree_compat](rust/rtree_compat)：字体度量与空间索引
  - [rust/writer_core](rust/writer_core)：PDF 内容流绘制、裁剪回放、字体映射、`ActualText`/`ToUnicode` 与写出
  - [rust/py_bridge](rust/py_bridge)：PyO3 扩展入口、异步回调调度与并发草排管线

---

## 配套版本与在 Zotero 中使用

| 组件 | 配套版本 | 负责的工作 |
| --- | --- | --- |
| [PDFMathTranslate-next](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.20) | `2.10.2+yk.20` | 任务配置、模型接口和翻译请求 |
| [BabelDOC](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.18) | `0.8.2+yk.18` | PDF 解析、公式与排版保护、字体和 PDF 输出 |

普通桌面用户直接下载 [Zotero PDF2zh (YK) 4.2.27](https://github.com/yankang104/zotero-pdf2zh/releases/tag/v4.2.27) 中的 `zotero-pdf-2-zh.xpi` 与 `server.zip` 即可。YK Server 4.2.27 首次启动会自动准备 Python 3.12 环境、按 SHA-256 校验安装引擎 wheel（非 Windows x64 从匹配标签源码编译）并下载字体与版面模型。

---

## 开发、构建与测试

### 安装配套依赖（Windows x64 / CPython 3.12）
在解压后的 `server` 目录中运行（修改 Rust 源码后需重新编译原生扩展，详见 [源码构建说明](docs/DEVELOPMENT.zh.md)）：

```powershell
$packages = @(python utils/engine_sources.py)
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve the YK engine versions" }
python -m pip install -r requirements.txt @packages
python -c "import babeldoc, pdf2zh_next; print(babeldoc.__version__, pdf2zh_next.__version__)"
```

### 运行测试与离线冒烟

```powershell
# 1. Rust 工作区单元测试（Windows GNU 构建建议使用纯英文路径隔离 Cargo 目标目录）
Set-Location rust
cargo test

# 2. Python 集成与回归测试（零网络请求）
Set-Location ..
python -m pytest -q tests

# 3. 轻量无密钥 PDF 解析/回写冒烟
babeldoc --openai --openai-api-key ci-dummy-key --files examples/ci/test.pdf --output tmp-smoke --only-parse-generate-pdf --skip-scanned-detection
```

更多环境配置、Rust 编译细节与三仓联调说明见 [源码构建说明](docs/DEVELOPMENT.zh.md) 和 [YK 开发指南](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/fork-development.md)。

---

## 维护与来源

由 [yankang104](https://github.com/yankang104) 维护，基于 [funstory-ai/BabelDOC](https://github.com/funstory-ai/BabelDOC)。感谢原作者和[上游贡献者](https://github.com/funstory-ai/BabelDOC/graphs/contributors)。本项目沿用 [GNU AGPLv3](LICENSE)。
