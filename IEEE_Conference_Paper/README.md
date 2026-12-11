# SeqVisionX IEEE Conference Paper — LaTeX Source Project

## Project Layout
```
IEEE_Conference_Paper/
├── main.tex
├── references.bib
├── IEEEtran.cls
├── IEEEtran.bst
├── sections/
│   ├── abstract.tex
│   ├── introduction.tex
│   ├── related_work.tex
│   ├── dataset.tex
│   ├── features.tex
│   ├── methodology.tex
│   ├── experimental_setup.tex
│   ├── results.tex
│   ├── ablations.tex
│   ├── explainability.tex
│   ├── system_engineering.tex
│   ├── limitations.tex
│   └── conclusion.tex
├── figures/
│   ├── pr_curves.png
│   ├── roc_curves.png
│   ├── confusion_matrices_top4.png
│   ├── early_prediction_curves.png
│   ├── global_shap_lightgbm.png
│   ├── global_shap_seqdt.png
│   ├── easp_gate_by_completion.png
│   └── local_explanation_example.png
├── README.md
└── compiled/
    └── final_paper.pdf
```

## Compilation Instructions

### Option 1: Using Tectonic (Recommended, Single-Command)
```bash
tectonic -X compile main.tex --outdir compiled
```
And rename or inspect `compiled/main.pdf` -> `compiled/final_paper.pdf`.

### Option 2: Standard LaTeX (`pdflatex` + `bibtex`, TeX Live / MiKTeX / Overleaf)
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
Upload the entire folder contents directly to Overleaf with `main.tex` selected as the root document.

## Author Block Note
Before final camera-ready submission, replace `[Faculty Official Email]` in `main.tex` with the verified official email address of **Mr. C. Sudharsana Reddy**.
