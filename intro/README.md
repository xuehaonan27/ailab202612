# 5 分钟选题介绍材料

本次生成的初稿包含：

- `slides.pdf` / `slides.html`：5 页幻灯片。PDF 可直接放映；HTML 源文件可修改。
- `one_page.pdf` / `one_page.html`：一页选题说明（A4，单页）。
- `positive_pairs.png`：SimCLR / SupCon / SupCon+U 的三种正样本配对示意图；源脚本为
  `make_positive_pair_figure.py`，在装有 matplotlib 的环境中运行即可重新生成。
- `talk_script.md`：5 分钟讲稿，含逐页时间控制、换页提示和可能被问到的问题。

数字来自 2026-12-15 的余弦主实验与 2026-12-21 的恒定学习率对照（各 5 个种子）；方法、逐次记录和基线复现在
[`../RESULTS.md`](../RESULTS.md) 与 `../results/` 中。幻灯片中的
`figures/schedule.png` 是四组采样时间表。

## 重新导出 PDF

本次用本机的 Google Chrome（headless）把 HTML 打印为 PDF；例如：

```bash
cd intro
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --disable-gpu --no-sandbox --user-data-dir=/tmp/chrome-profile \
  --no-pdf-header-footer --print-to-pdf="$PWD/slides.pdf" "file://$PWD/slides.html"
```

一页说明同理，把 `slides` 换成 `one_page`。页面尺寸在各自的 CSS 中固定
（幻灯片 13.333in × 7.5in，一页说明 A4）。

初稿中没有写团队姓名和具体课程名，可在标题页/页脚自行补上。
