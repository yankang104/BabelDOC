# BabelDOC (YK)

从 PDF 中识别段落、图形和公式。发送前，程序在本地保护识别出的公式、数值单位和引用。批量译文按段落编号配对，先恢复可确定的格式和数值标记，再对缺失或校验失败的段落单独补译一次。通过校验的译文可立即测宽、断行和草排。全文完成后统一字号并生成 PDF。配套的 YK Server 会按编号分开参考文献，并为能明确定位的图表和文献引用补充跳转。

[下载 Zotero PDF2zh (YK)](https://github.com/yankang104/zotero-pdf2zh/releases/latest) · [安装与升级](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/installation.md) · [引擎发布包](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.18) · [反馈问题](https://github.com/yankang104/zotero-pdf2zh/issues)

![YK 双语排版示例，由本地模拟接口提供译文，左侧为原文，右侧为译文。](docs/images/yk-bilingual.png)

*YK 双语排版示例，由本地模拟接口提供译文，左侧为原文，右侧为译文。*

## 在 Zotero 中使用

Windows x64 用户只需下载同一份 [YK 正式发布](https://github.com/yankang104/zotero-pdf2zh/releases/latest)中的两个文件。

1. 在 Zotero 的「工具 → 插件」中，点齿轮，选择「从文件安装插件」，打开 `zotero-pdf-2-zh.xpi`。
2. 完整解压 `server.zip`，双击 `server/Start-Server-Windows.cmd`，等待「翻译环境已就绪」。翻译期间保持窗口开启。
3. 在 Zotero 中右键原文 PDF，选择双语对照或单语翻译。译文会保存到同一条目下。

YK Server 4.2.26 首次启动会按依赖清单自动下载 Python、下列引擎及依赖、字体和版面模型，以后复用。在线翻译会将待译内容发给所选服务商。

| 组件 | 配套版本 | 负责的工作 |
| --- | --- | --- |
| [PDFMathTranslate-next](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.20) | `2.10.2+yk.20` | 任务配置、模型接口和翻译请求 |
| [BabelDOC](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.18) | `0.8.2+yk.18` | PDF 解析、字体、排版和输出 |

## 开发与验证

`0.8.2+yk.18` 让分数线和裁剪范围随公式一起移动，改善了部分 PDF 的等号识别与复制，并让下标跟随变量换行。

`0.8.2+yk.17` 修复了相邻两行公式中方括号和根号被错分到上一行的问题。分行时会核对符号的可见范围和相邻字形的绘制顺序。

引擎将行内公式作为完整占位符随原段落翻译，单独成行的公式留在原页位置，不发送给模型。图片及其他未翻译内容也保留原位置，译文按段落宽度两端对齐。

`0.8.2+yk.12` 按字体属性识别局部粗体和斜体。跨页或跨栏时，引擎尽量把完整句子交给模型，再按原版面分配译文。遇到标记缺失或错位时，引擎保留已通过检查的独立译文，只补译受影响的内容。

从 `0.8.2+yk.11` 起，引擎会自动处理[特定的正文请求错误](babeldoc/rust_translation_service.py)。重发和补译可能计费。

1. 服务返回 HTTP 400，只提示无法处理请求、请检查请求参数时，引擎原样重发该批一次。收到有效译文就直接使用。只缺部分译文时，只补译相应段落。
2. 整批仍被拒时，引擎用已识别的独立段落各补译一次，不再切分句子。服务明确报告输入过长时，直接逐段补译。响应头已指定重试策略或等待时间时，引擎不额外重发原批。超出分组上限的长段可能分批处理。
3. 补译仍被拒的段落保留原文，后续批次继续翻译。质量报告列出待核对段落数和页码。鉴权失败、额度不足和明确的配置错误仍会中止任务。

在 Windows x64 的独立 CPython 3.12 环境中，从解压后的 `server` 目录运行以下命令。其他平台需要 Rust、Cargo 和系统编译工具来构建配套 BabelDOC。

```powershell
$packages = @(python utils/engine_sources.py)
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve the YK engine versions" }
python -m pip install -r requirements.txt @packages
python -c "import babeldoc, pdf2zh_next; print(babeldoc.__version__, pdf2zh_next.__version__)"
```

[源码构建说明](docs/DEVELOPMENT.zh.md) · [PDF 处理入口](babeldoc/format/pdf/high_level.py) · [Rust 排版流程](rust/pipeline_stages) · [YK 插件与服务端开发说明](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/fork-development.md)

## 维护与来源

由 [yankang104](https://github.com/yankang104) 维护，基于 [funstory-ai/BabelDOC](https://github.com/funstory-ai/BabelDOC)。感谢原作者和[上游贡献者](https://github.com/funstory-ai/BabelDOC/graphs/contributors)。项目沿用 [GNU AGPLv3](LICENSE)。
