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
    ├── 06_results.tex        # current results + training-progress tables
    ├── 07_discussion.tex
    └── 08_conclusion.tex
```

`sections/06_results.tex` is now populated with the current available CSV/WandB
numbers. As new runs complete, update the tables from:
- `results/multitask_base/tables/evaluation_results.csv`
- `results/v2_multitask_base/logs/wandb/.../wandb-summary.json`

## Slides

The companion deck lives next to the report:

```bash
python ../scripts/make_slides.py --out ./TaskCondDiff_Slides.pptx
```
