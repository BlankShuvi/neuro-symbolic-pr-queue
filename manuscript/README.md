# Manuscript Directory

1. 确定目标投稿渠道后，从 `/Users/admin/.agents/skills/ml-paper-writing/templates/` 拷贝官方 LaTeX 模板到本目录（内置 `acl`、`colm2025`、`neurips2025`、`iclr2026`、`icml2026`、`aaai2026`）。
2. 所有数据表格通过 `\input{tables/main_results.tex}` 引入，禁止手动改写脚本生成的实验数字。
3. 所有参考文献写入 `references.bib`，且**每条必须经 `arxiv` 或 `semantic-scholar` MCP 检索验证**。
4. 完成后打包本目录上传 [Overleaf](https://www.overleaf.com) 编译检查 PDF 排版。
