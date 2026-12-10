# Report

Build:

    cd report
    latexmk -pdf main.tex

`main.tex` holds the preamble, title, the `\section{Methods}` and
`\section{Results}` headings, and the bibliography. Everything else is one file
per section or subsection in `sections/`:

| File | Section |
|---|---|
| `abstract.tex` | Abstract |
| `1_introduction.tex` | 1. Problem Formulation and Significance |
| `2_related_work.tex` | 2. Related Work and Positioning |
| `3_1_datasets.tex` | 3.1 Datasets |
| `3_2_linear_probing.tex` | 3.2 Linear Probing |
| `3_3_positional.tex` | 3.3 Positional Analysis |
| `3_4_matched_controls.tex` | 3.4 Matched Controls in the Data |
| `3_5_vector_ablation.tex` | 3.5 Vector Ablation |
| `4_1_baseline.tex` | 4.1 Frozen Probe Results as Baseline |
| `4_2_positional.tex` | 4.2 Positional Analysis |
| `4_3_matched_controls.tex` | 4.3 Matched Controls in the Data |
| `4_4_vector_ablation.tex` | 4.4 Vector Ablation |
| `5_discussion.tex` | 5. Discussion, Limitations, Conclusion |
| `ai_statement.tex` | Statement on AI Tool Use |

Agree who owns which files before editing. Git merges cleanly when two people
change different files, and badly when they change the same LaTeX paragraph.

Figures and tables sit in the file of the subsection that uses them; the PNGs are
in `figures/`. A missing figure renders as a placeholder box instead of breaking
the build.

`hoi_sections_full.tex.bak` is an older, longer version of Sections 3.3 to 5 with
the LEACE erasure, sparse-autoencoder family ablation and per-residue attribution
work, cut because those results are not in the presentation deck. Restoring any
of it needs a LEACE bibliography entry (Belrose et al., NeurIPS 2023).

Builds with a basic TeX Live or TinyTeX install.
