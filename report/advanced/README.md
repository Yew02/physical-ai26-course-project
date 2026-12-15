# Advanced Level sections of the report

Each file is `\input` into `../main.tex` at the place the course spec (Section 6.3) asks for the
"(Advanced)" items, so the report keeps the required order. Edit only these files; `main.tex` does not
need to change. Text in `\todo{...}` shows in red and must be replaced or removed before submission.

| File | Report section |
|---|---|
| `task.tex` | 1 Task Description: task and motivation |
| `data.tex` | 2 Data Collection: changes compared with the Entry Level |
| `training.tex` | 3 Policy Training |
| `evaluation.tex` | 4 Experimental Results: Performance Evaluation |
| `discussion.tex` | 5 Discussion |
| `resources.tex` | 7 Resources (items of the list) |
| `reproducibility.tex` | Appendix: evaluation protocol and reproducibility checklist |

Figures go in `../figures/` with an `adv_` prefix. Build: `latexmk -pdf main.tex` in `report/`.
The whole report (Entry + Advanced, references and appendices) must fit in 15 pages.
