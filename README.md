# Can a neural network hedge a barrier reverse convertible better than Black-Scholes?

Semester project, Advanced Data Analytics, HEC Lausanne (Prof. D. Karyampas), autumn 2026.
Author: Saad Chraibi. Paper: `paper.pdf`. Recording: [watch the video](https://unils-my.sharepoint.com/:v:/r/personal/saad_chraibi_unil_ch/_layouts/15/stream.aspx?id=%2Fpersonal%2Fsaad_chraibi_unil_ch%2FDocuments%2FRPReplay_Final1798368852.mov&share=cQp6mzYM9vTDRqs_0-pCVYpYEgUDupupTTyFpJS3htvJI7T3zA).

A barrier reverse convertible (BRC) contains a down-and-in put, sold by the investor and bought by the issuing
bank. This project hedges that put daily on 285 real one-year products (S&P 500, 1999-2025) with the
Black-Scholes delta and with a neural network trained to limit tail losses, for both sides of the contract.

**Result.** For the bank, the network is worse than the delta hedge; for the investor, it is better. On both
sides it mainly learns to hold less of the index, which protects a put seller and exposes a put buyer.

## Run everything with one command

```bash
git clone https://github.com/saadsch/Deep-Hedging.git
cd Deep-Hedging
pip install -r requirements.txt
python main.py
```

- **Without the licensed data (about 3 minutes):** runs the tests and the simulated experiment, then rebuilds all results
  tables (`paper/tables/`) and three of the four figures (`figures/`) from the saved results. The other steps are skipped.
- **With the data in `data/raw/` (about 20 minutes):** runs everything, including the real-price experiment.
  `python main.py --quick` skips the steps that need the data.

Tested on Linux with Python 3.13, numpy 2.5, pandas 3.1, scipy 1.18, matplotlib 3.11 and pyarrow 27.

## The steps one by one, in this order (from the project root)

| Step | Command | What it does | Time | Licensed data? |
|---|---|---|---|---|
| 1 | `extraction/extract_cedif.ps1` | keeps the S&P 500 rows of the raw files (at CEDIF, Windows) | ~1.5 h | yes |
| 2 | `python src/build_dataset.py` | cleans the data, writes `data/clean/` | 1 min | yes |
| 3 | `python src/real_inputs.py` | daily rate, dividend yield, volatilities, fair coupon and its figure | 2 min | yes |
| 4 | `python -u src/simulation_check.py` | controlled experiment in a simulated market | 2 min | no |
| 5 | `python -u src/both_sides.py` | **main experiment**, bank and investor | 10 min | yes |
| 6 | `python -u src/option_hedge.py` | investor's side with an added option | 4 min | yes |
| 7 | `python src/short_benchmark.py` | investor's side, constant index shorts | 10 s | yes |
| 8 | `python src/analyse_results.py` | confidence intervals and diagnosis | 10 s | no |
| 9 | `python src/make_paper_assets.py` | all results tables and the other figures | 10 s | no |

`main.py` runs the tests and steps 2 to 9. Everything runs in the course's Nuvolos workspace (1 vCPU, 4 GB). No other resource is needed. Seeds are fixed.
Without the licensed data, steps 4, 8 and 9 still run, because the results of steps 5-7 are saved in `results/`.

Tests, without licensed data: `python tests/test_core.py`

Exploratory scripts, kept for transparency: `delta_hedge.py` (first simulation), `deep_hedge.py` (network class and
first simulation), `backtest_real.py` and `backtest_bootstrap.py` (shared functions and first backtests),
`enhance_objective.py` (choice of lambda), `tune_validated.py` (alternative settings, none kept).

## Data and licence

OptionMetrics IvyDB US v7.0, accessed at CEDIF, HEC Lausanne. **The licence does not allow redistribution, so the data
are not in this repository.** To obtain them, ask CEDIF for access, run step 1 on the folders with the monthly
history files (December 1999 to August 2025), then copy these files into `data/raw/`:

`IVYSECPR_SPX_ALL.txt`, `IVYIDXDV_SPX_ALL.txt`, `IVYVSURF_SPX_ALL.txt`, `IVYZEROC_ALL.txt`, `IVYSECURD.zip`

The files in `results/` contain only profits and losses computed by this project.

## Tools

Most of the code was written with Claude (Anthropic), as stated in each file and in the appendix of the paper.
