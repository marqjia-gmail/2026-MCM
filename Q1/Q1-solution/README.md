# Q1-solution

This folder contains a fast, reproducible implementation for **MCM 2026 Problem A – Question 1**.

## Files

- `q1_soc_model.py`: runnable script (saves figures + CSVs and prints key tables)
- `data/`: generated CSV outputs
- `figures/`: generated figures (PNG)

## Run

Use the existing venv Python:

```bash
cd "/Users/marqjia/Documents/2026MCM:ICM/2026-A解题/Q1/Q1-solution"
/Users/marqjia/.venvs/mcm2026/bin/python q1_soc_model.py --seed 20260131

# With temperature sensitivity sweep (constant-T + sweep figure)
/Users/marqjia/.venvs/mcm2026/bin/python q1_soc_model.py --seed 20260131 --temp-model linear --schedule-temp 25 --do-temp-sweep
```

If you see `ModuleNotFoundError: matplotlib`, install it:

```bash
/Users/marqjia/.venvs/mcm2026/bin/python -m pip install matplotlib
```

## Common issues

1) Chinese fonts / minus sign
- The script auto-selects a Chinese-capable font and sets `axes.unicode_minus=False`.

2) No GUI display
- If matplotlib uses a non-interactive backend (e.g., `Agg`), the script will save figures and skip `plt.show()`.
