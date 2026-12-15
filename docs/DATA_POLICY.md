# Data policy

The hackathon dataset is shared under the organisers' terms. This repository follows them:

1. **Code only.** No raw data, no samples, no derived files (features, predictions, trained models, metric files computed on the data, figures) are ever committed.
2. **Guard rails.** `.gitignore` excludes data folders and data file types (`*.parquet`, `*.csv`, `*.json`, `*.txt` except `requirements.txt`, notebooks, model files). `scripts/train_forecast.py` and `scripts/build_insights.py` exit if `--out` points inside the repository.
3. **Tests use synthetic data.** `scripts/make_synthetic.py` generates every value from random processes; only the column names match the data dictionary.
4. **Where the data lives.** On team members' machines or an approved private environment, outside this repository, and it is deleted when the organisers ask.

Before every commit: `git status` should list only `.py`, `.md`, `.toml`, `requirements.txt` and `.gitignore` files.
