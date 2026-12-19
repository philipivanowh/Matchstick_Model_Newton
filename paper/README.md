# Matchstick friction in Newton: paper

`matchstick_newton.pdf` is the built paper (6 pages, Hoanglan Ha, McGill University). Source: `matchstick_newton.tex` with `references.bib` and `figures/`; compile with pdfLaTeX + BibTeX or Tectonic
(Overleaf: upload `matchstick_newton_overleaf.zip`). Fill in the author block before sending.

## Reproducing the numbers

Each script runs in the Newton container and writes to `data/`:

```bash
./run.sh paper/experiments/exp_accuracy.py    # critical angles, oblique sliding, two-grain blend (~1 min)
./run.sh paper/experiments/exp_behaviour.py   # Fig. 3 fields, Suzanne, ski course (~3 min)
./run.sh paper/experiments/exp_checks.py      # coefficient order, dt and impratio (~2 min)
./run.sh paper/experiments/exp_timing.py      # cost per step; run alone, nothing else on the CPU (~2 min)
./run.sh paper/experiments/exp_control.py     # cone shape vs cost, friction ratio vs direction; run alone (~1.5 min)
./run.sh paper/experiments/exp_recheck.py     # unit tests with the kernel off, Suzanne tilt and turning (~1 min)
./run.sh paper/experiments/plot_figures.py    # figures/*.pdf from data/
./run.sh paper/experiments/exp_snapshots.py   # scene frames for the renders (~2 min)
~/.venvs/polyscope/bin/python paper/experiments/render_pictures.py   # figures/render_*.png, on the Mac (Polyscope)
```

Measured on an Intel Core i7-9750H through Colima (10 vCPUs), Warp CPU device, Newton commit 49634863.
