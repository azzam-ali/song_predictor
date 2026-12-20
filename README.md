# Predicting Song Popularity from Spotify Audio Features

**AI-211 Artificial Intelligence and Machine Learning, Fall 2026 | GIK Institute, FCSE | Section C1 | Group 17**
**Track:** Machine Learning (Prediction)

| Member | Reg. No. |
|---|---|
| Kashmala Amer | 2025338 |
| Azzam Ali Abbasi | 2025177 |

## Overview

This project asks: **how much of a track's Spotify popularity (0-100) can be explained by its audio features alone?**
It is framed as a supervised regression problem. We compare a train-mean baseline, linear regression, Ridge, a decision tree, a random forest and K-nearest neighbours (KNN), evaluated on an **artist-grouped** 80/20 split so that no artist appears in both the training and test data (no leakage).

**Main finding:** audio features carry a real but weak signal. The best model (random forest) reaches test R² = 0.089 (95% bootstrap CI 0.081-0.098, MAE 15.9 vs 17.4 for the baseline), so about 91% of the variance is unexplained. A regularised re-run reaches the same ceiling (R² about 0.08). Artist fame, genre, release date and playlist exposure are not in the data, and they likely explain most of the rest.

The full write-up is in [`report.pdf`](report.pdf).

## Dataset

- **Spotify Tracks Dataset** (public; Kaggle / Hugging Face, by Maharshi Pandya): 114,000 rows, 125 genres.
- It is **not** stored in this repository (it is large). Follow the steps below to obtain and prepare it.

### How to obtain and prepare the dataset

Choose **one** of the options. In every case the end result should be a file named `dataset.csv`.

**Option A: Kaggle website (easiest)**
1. Sign in at [kaggle.com](https://www.kaggle.com) and search for **"Spotify Tracks Dataset"** (by Maharshi Pandya).
2. Click **Download**, unzip the file, and keep the CSV as `dataset.csv`.

**Option B: Kaggle command line**
```bash
pip install kaggle
# put your API token (kaggle.json) in ~/.kaggle/ first
kaggle datasets download -d maharshipandya/-spotify-tracks-dataset
unzip -o -spotify-tracks-dataset.zip
```
(If the dataset slug has changed, copy it from the dataset's Kaggle page.)

**Option C: Hugging Face (no account needed)**
```python
import pandas as pd
df = pd.read_csv("https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv")
df.to_csv("dataset.csv", index=False)
```
If the link does not work, open the dataset page on Hugging Face (`maharshipandya/spotify-tracks-dataset`) and download the CSV manually.

**Option D: Running on Kaggle (what we used)**
Open a new Kaggle notebook, click **Add Input**, search for "Spotify Tracks Dataset", and add it. The notebook finds the CSV automatically under `/kaggle/input`.

**Where to put the file**
- Locally: place `dataset.csv` in the repository root (or any folder) and set the data path at the top of the notebook (see "How to reproduce").
- On Kaggle: nothing to do, the notebook searches `/kaggle/input`.

**Check the file is correct** (expected: 114,000 rows):
```python
import pandas as pd
df = pd.read_csv("dataset.csv")
print(df.shape)                     # (114000, 21)
print(df.columns.tolist())
print(df["popularity"].describe())
```
The columns should include `track_id`, `artists`, `popularity`, `duration_ms`, `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo` and `track_genre`.

**No manual cleaning is needed.** The notebook (cell 1) does all preprocessing automatically: it drops missing rows, removes duplicate tracks by `track_id` (89,740 tracks remain), extracts the primary artist for grouping, builds the features, creates the artist-grouped 80/20 split (seed 42) and saves it to `split.joblib`.

- No personal data. Track and artist names are used only for de-duplication and grouping, never as features. Genre is not used as a feature.

**Preprocessing:** drop missing rows (1), remove duplicate tracks by `track_id` (a track repeats across genres) giving 89,740 tracks by 17,648 primary artists, standardise features for the linear models and KNN. 10.5% of tracks have popularity exactly 0 and are kept in the main experiment.

**Features:** danceability, energy, loudness, tempo, acousticness, instrumentalness, valence, speechiness, liveness, duration_ms, mode, key (one-hot).

## Method summary

- **Split:** `GroupShuffleSplit` by primary artist, 80/20, seed 42 (70,736 train / 19,004 test tracks; 14,118 / 3,530 artists).
- **Tuning:** grouped 5-fold cross-validation on the training set only (the test set is never used for tuning).
- **Models:** baseline (train mean), Linear Regression, Ridge, Decision Tree, Random Forest, KNN.
- **Metrics:** MAE, RMSE, R² on the test set; train-test R² gap (overfitting); 95% bootstrap CIs (1,000 resamples); permutation importance; sensitivity run excluding zero-popularity tracks.

Two configurations were run:

- **Experiment 1 (main, follows the proposal):** all six models, 23 inputs (key one-hot + mode). Run locally in VS Code.
- **Experiment 2 (regularised re-run):** key and mode dropped (10 inputs), tighter random-forest depth limits, wider KNN search, predictions clipped to [0, 100]. This is the code in the notebook, run on Kaggle.

## Results (test set)

**Experiment 1**

| Model | CV RMSE | Test MAE | Test RMSE | Test R² | R² gap |
|---|---:|---:|---:|---:|---:|
| Baseline (train mean) | 20.52 | 17.41 | 20.84 | -0.003 | 0.003 |
| Linear Regression | 20.22 | 16.94 | 20.58 | 0.021 | 0.012 |
| Ridge | 20.22 | 16.94 | 20.57 | 0.022 | 0.011 |
| Decision Tree | 19.93 | 16.40 | 20.28 | 0.050 | 0.049 |
| **Random Forest** | **19.46** | **15.90** | **19.85** | **0.089** | 0.252 |
| KNN | 19.68 | 16.29 | 20.05 | 0.071 | 0.894 |

**Experiment 2 (regularised):** Linear 0.0215, KNN 0.0730, Random Forest 0.0828 (MAE 16.14, gap 0.094).

**Most informative features (permutation importance):** acousticness, instrumentalness, valence, danceability, duration. Key is uninformative.

## Repository structure

```
.
├── README.md
├── report.pdf
├── requirements.txt
├── MLPROJECT.ipynb          # notebook (Experiment 2 pipeline, cells 1-5)
└── results/
    ├── experiment1/         # main run: CSV tables, PNG figures, log.txt
    └── experiment2/         # regularised re-run: notebook_output_log.txt, model_comparison_plots.png
```

Large files such as the saved models (`*.joblib`) and `split.joblib` are not uploaded; they are recreated by running the notebook.

Notebook cells: (1) data loading, preprocessing and artist-grouped split, (2) linear regression and Ridge, (3) KNN, (4) random forest and feature importance, (5) final comparison and plots.

## How to reproduce

1. **Install dependencies** (Python 3.9+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Get the data:** follow "How to obtain and prepare the dataset" above and place `dataset.csv` somewhere accessible.
3. **Set paths:** the notebook was written for Kaggle. It searches `/kaggle/input` for a CSV and writes outputs to `/kaggle/working/outputs_v2`. To run locally, set the data path to your `dataset.csv` and `OUT_DIR` to a local folder (e.g. `outputs_v2`) at the top of the notebook.
4. **Run the cells in order (1 to 5).** Cell 1 saves the split to `split.joblib`; cells 2-4 each train a model and save results, predictions and models; cell 5 builds the comparison table and figures. Cells skip finished models unless `FORCE_RERUN = True`.
5. The random seed is fixed (`SEED = 42`). The random forest is the slowest step (it took about 12 minutes in Experiment 1).

## Limitations

The main limitation is that **artist popularity was not included as an input**. Popularity probably depends strongly on how well known the artist is, which audio features cannot capture, and this likely explains much of the low R². Adding artist-level popularity is the most obvious extension. Results show association, not causation.

## References

1. M. Pandya, "Spotify Tracks Dataset," Kaggle / Hugging Face.
2. L. Breiman, "Random forests," *Machine Learning*, 45(1), 5-32, 2001.
3. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 12, 2825-2830, 2011.
4. B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.

## AI use disclosure

AI was used in a limited way. The experiments were run by the authors.
