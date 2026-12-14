# BabelDOC (YK)

把原 PDF 的段落、字体和页面结构交给翻译流程，再把译文排回页面。此版处理裁切区域内的文字和备用字形，写出时保留批注，修复页面框时跳过空闲对象。双栏、扫描页和复杂公式仍建议先试一页。

[下载 Zotero PDF2zh (YK)](https://github.com/yankang104/zotero-pdf2zh/releases/latest) · [安装与升级](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/installation.md) · [引擎发布包](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.2) · [反馈问题](https://github.com/yankang104/zotero-pdf2zh/issues)

![YK 双语排版示例，由本地模拟接口提供译文，左侧为原文，右侧为译文。](docs/images/yk-bilingual.png)

*YK 双语排版示例，由本地模拟接口提供译文，左侧为原文，右侧为译文。*

## 在 Zotero 中使用

从同一份 YK 正式发布下载 `zotero-pdf-2-zh.xpi` 和 `server.zip`。Windows x64 用户安装 uv 和 Python 3.12，完整解压服务包并启动 `server/Start-Server-Windows.cmd`。在 Zotero 中从文件安装 XPI，打开 PDF2zh 设置，填写终端显示的地址并检查连接。默认地址为 `http://127.0.0.1:8891`，端口被旧版占用时新版会另选端口。首次启动需要联网准备依赖，首次翻译还会下载模型和字体。

YK Server 4.2.6 已配套以下两个引擎，使用插件时无需单独安装。旧环境请保留在原目录，避免混用不同版本。在线翻译会将待译文本发给所选服务商。

| 组件 | 配套版本 | 负责的工作 |
| --- | --- | --- |
| [PDFMathTranslate-next](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.4) | `2.10.2+yk.4` | 模型接口、翻译请求和完整性检查 |
| [BabelDOC](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.2) | `0.8.2+yk.2` | PDF 解析、字体、排版和输出 |

## 开发与验证

在 Windows x64 的独立 CPython 3.12 环境中，从解压后的 `server` 目录运行以下命令。其他平台需要 Rust、Cargo 和系统编译工具来构建配套 BabelDOC。

```powershell
python -m pip install --find-links wheels "BabelDOC==0.8.2+yk.2" "pdf2zh-next==2.10.2+yk.4" "PyMuPDF==1.28.2"
python -c "import babeldoc, pdf2zh_next; print(babeldoc.__version__, pdf2zh_next.__version__)"
```

[源码构建说明](docs/DEVELOPMENT.zh.md) · [PDF 处理入口](babeldoc/format/pdf/high_level.py) · [Rust 排版流程](rust/pipeline_stages) · [YK 插件与服务端开发说明](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/fork-development.md)

## 维护与来源

由 [yankang104](https://github.com/yankang104) 维护，基于 [funstory-ai/BabelDOC](https://github.com/funstory-ai/BabelDOC)。感谢原作者和[上游贡献者](https://github.com/funstory-ai/BabelDOC/graphs/contributors)。项目沿用 [GNU AGPLv3](LICENSE)。
