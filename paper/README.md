# Course Paper

**When Should Scarce Labels Appear? Temporal Batch Scheduling for Semi-Supervised Contrastive Learning**

The compiled paper is `main.pdf` (8 pages, CVPR 2027 format, including references).

## Format and template

- Official CVPR 2027 author kit, branch `cvpr2027`: <https://github.com/cvpr-org/author-kit/tree/cvpr2027>
- `cvpr.sty` and `ieeenat_fullname.bst` are copied unchanged from that kit.
- The paper uses the non-anonymous camera-ready style with page numbers (`\usepackage[pagenumbers]{cvpr}`), because this is a course submission, not a double-blind review submission.
- **Haonan Xue** and **Changshu Yan** (Peking University) share the equal-contribution footnote.

## Rebuild

Run the following commands from this directory with TeX Live, including pdfLaTeX, BibTeX, the CVPR template dependencies and the balance package.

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

To reproduce Table 5 from the archived predictions, run `python3 -B paper/check_equivalence.py` from the project root. This calculation uses NumPy and requires no training.

## Contents

- `main.tex`, `main.bib`, `sections/` — manuscript source
- `figures/fig1_overview.pdf`, `fig2_control.pdf`, `fig3_analysis.pdf` — vector figures used in the paper
- `figures/*.png` — raster previews of the same figures
- `make_figures.py` — reproducible figure generation script
- `check_equivalence.py` — paired intervals and equivalence tests at two margins
