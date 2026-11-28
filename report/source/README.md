# 报告源码

`main.tex` 与 `figures/` 九张 PDF 配图对应仓库中的 13 页修订版报告。中文使用 ctex，优先 SimSun/SimHei，并提供 Fandol 回退。

安装包含 ctex 和所需字体的 TeX 环境后，在本目录用 XeLaTeX 编译两遍，或使用 Tectonic：

```bash
xelatex main.tex
xelatex main.tex
```

这里提供正文与九张最终配图，可直接重新排版编译；历史绘图工作区另行保存。图表数值来源见 `../../results_summary/README.md`。结果更新时，同步修改正文、表格和配图，再生成 PDF。
