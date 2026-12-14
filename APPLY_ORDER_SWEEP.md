# Gap-vs-QAOA sweep — run from D:\Rudraksh\CAP-QAOA

    Copy-Item "$HOME\Downloads\gap_sweep.zip" .
    Expand-Archive -Force gap_sweep.zip .
    python tests\sweep_gap.py --dry-run          # lists the scans it will run
    python tests\sweep_gap.py                    # overnight, resumable
    python results\figures\plot_gap_vs_qaoa.py   # figure + Spearman table

If it stops midway, run `python tests\sweep_gap.py` again; finished scans are skipped.
Progress and any errors: results\sweep_log.txt
