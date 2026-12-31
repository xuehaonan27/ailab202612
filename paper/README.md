# Course Paper

**When Should Scarce Labels Appear? Temporal Batch Scheduling for Semi-Supervised Contrastive Learning**

The compiled paper is `main.pdf` (8 pages, CVPR 2027 format, including references).

## Format and template

- Official CVPR 2027 author kit, branch `cvpr2027`: <https://github.com/cvpr-org/author-kit/tree/cvpr2027>
- `cvpr.sty` and `ieeenat_fullname.bst` are copied unchanged from that kit.
- The paper uses the non-anonymous camera-ready style with page numbers (`\usepackage[pagenumbers]{cvpr}`), because this is a course submission, not a double-blind review submission.
- Author block in `main.tex` is set to **Haonan Xue, Peking University, xuehaonan27@gmail.com**. Edit it if a Chinese name, student ID, or a different email/affiliation should appear.

## Rebuild

From this directory, with a TeX Live installation containing `pdflatex` and `bibtex`:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The figures are vector PDFs generated directly from the audited CSV and ZIP result archives in `../results/`:

```bash
python3 make_figures.py
```

`make_figures.py` requires NumPy and Matplotlib. The paper's numbers were independently checked against the 40-run archives by `../code/check_results.py` and `../code/compare_lr.py`.

## Contents

- `main.tex`, `main.bib`, `sections/` — manuscript source
- `figures/fig1_overview.pdf`, `fig2_control.pdf`, `fig3_analysis.pdf` — vector figures used in the paper
- `figures/*.png` — raster previews of the same figures
- `make_figures.py` — reproducible figure generation script
