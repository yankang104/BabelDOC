# BabelDOC (YK)

把原 PDF 的段落、字体和页面结构交给翻译流程，再把译文排回页面。此版处理裁切区域内的文字和备用字形，写出时保留批注，修复页面框时跳过空闲对象。双栏、扫描页和复杂公式仍建议先试一页。

[下载 Zotero PDF2zh (YK)](https://github.com/yankang104/zotero-pdf2zh/releases/latest) · [安装与升级](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/installation.md) · [引擎发布包](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.2) · [反馈问题](https://github.com/yankang104/zotero-pdf2zh/issues)

![YK 双语排版示例，由本地模拟接口提供译文，左侧为原文，右侧为译文。](docs/images/yk-bilingual.png)

*YK 双语排版示例，由本地模拟接口提供译文，左侧为原文，右侧为译文。*

## 在 Zotero 中使用

Windows x64 用户只需下载同一份 [YK 正式发布](https://github.com/yankang104/zotero-pdf2zh/releases/latest)中的两个文件。

1. 在 Zotero 的「工具 → 插件」中，点齿轮，选择「从文件安装插件」，打开 `zotero-pdf-2-zh.xpi`。
2. 完整解压 `server.zip`，双击 `server/Start-Server-Windows.cmd`，等待「翻译环境已就绪」。翻译期间保持窗口开启。
3. 在 Zotero 中右键原文 PDF，选择双语对照或单语翻译。译文会保存到同一条目下。

YK Server 4.2.8 首次启动会按依赖清单自动下载 Python、下列引擎及依赖、字体和版面模型，以后复用。在线翻译会将待译内容发给所选服务商。

| 组件 | 配套版本 | 负责的工作 |
| --- | --- | --- |
| [PDFMathTranslate-next](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.4) | `2.10.2+yk.4` | 模型接口、翻译请求和完整性检查 |
| [BabelDOC](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.2) | `0.8.2+yk.2` | PDF 解析、字体、排版和输出 |

## 开发与验证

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
