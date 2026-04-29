# Report build

IEEE-style conference paper for **TaskCondDiff**.

## Build

```bash
cd report
pdflatex report.tex
bibtex report
pdflatex report.tex
pdflatex report.tex
```

(Or use `latexmk -pdf report.tex`.)

## Sections

```
report/
├── report.tex                # main document
├── references.bib
└── sections/
    ├── 01_introduction.tex
    ├── 02_related_work.tex
    ├── 03_background.tex     # forward / reverse / DDIM math
    ├── 04_method.tex         # task-cond U-Net + combined loss
    ├── 05_experiments.tex    # datasets, metrics, sampling
    ├── 06_results.tex        # tables (TBD until run_all completes)
    ├── 07_discussion.tex
    └── 08_conclusion.tex
```

After `run_all.ps1` completes, fill in the `TBD` cells in
`sections/06_results.tex` from `results/v2_multitask_base/metrics.json`,
then rebuild.

## Slides

The companion deck lives next to the report:

```bash
python ../scripts/make_slides.py --out ./TaskCondDiff_Slides.pptx
```
