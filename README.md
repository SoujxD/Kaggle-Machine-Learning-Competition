# 🎙️ Podcast Listening Time Prediction
### Kaggle Playground Series S5E4 | Regression Challenge

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-Latest-green)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-orange)
![CatBoost](https://img.shields.io/badge/CatBoost-Latest-yellow)
![Score](https://img.shields.io/badge/Private%20RMSE-12.76-brightgreen)
![Rank](https://img.shields.io/badge/Rank-Top%2035--40%25-blue)

---

## 📌 Overview

This repository contains my end-to-end machine learning solution for the **Kaggle Playground Series Season 5, Episode 4** competition — predicting how long a listener will tune into a podcast episode.

- **Task:** Regression — predict `Listening_Time_minutes`
- **Evaluation Metric:** Root Mean Squared Error (RMSE)
- **Dataset Size:** 750,000 training rows | 250,000 test rows
- **Final Private Leaderboard RMSE:** `12.76`
- **Ranking:** Top 35–40% globally

---

## 📂 Repository Structure

```
├── solution.py             # Full ML pipeline
├── README.md               # You are here
├── submission.csv          # Final submission file
└── notebooks/
    └── podcast_prediction.ipynb   # Jupyter notebook version
```

---

## 📊 Dataset

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| train.csv | 750,000 | 12 | Training data with target |
| test.csv | 250,000 | 11 | Test data without target |
| sample_submission.csv | 250,000 | 2 | Submission template |

**Features include:**
- `Podcast_Name` — name of the podcast
- `Episode_Title` — title of the episode
- `Episode_Length_minutes` — total length of episode
- `Genre` — podcast genre (Sports, Technology, etc.)
- `Host_Popularity_percentage` — host popularity score
- `Guest_Popularity_percentage` — guest popularity score
- `Number_of_Ads` — number of ads in the episode
- `Publication_Day` — day of the week published
- `Publication_Time` — time of day published
- `Episode_Sentiment` — sentiment of the episode

---

## 🔧 Solution Pipeline

### 1. Data Cleaning
- Capped `Episode_Length_minutes` outliers at 300 mins (max realistic podcast length)
- Capped `Number_of_Ads` at 10 (one row had 2,063 — clearly erroneous)
- Clipped `Host_Popularity` and `Guest_Popularity` to valid range [0, 100]

### 2. Feature Engineering
Created 10+ new features from raw data:

| Feature | Description |
|---------|-------------|
| `host_x_guest` | Multiplicative interaction of host × guest popularity |
| `avg_popularity` | Average of host and guest popularity |
| `popularity_diff` | Difference between host and guest popularity |
| `ads_per_minute` | Ad density per minute of content |
| `ep_len_sq` | Squared episode length (captures non-linearity) |
| `log_ep_len` | Log transform of episode length |
| `ep_len_missing` | Binary flag for missing episode length |
| `guest_missing` | Binary flag for missing guest popularity |
| `is_weekend` | Binary flag for weekend publication |
| `episode_num` | Episode number extracted from title |

### 3. Target Encoding (Leak-Safe)
- Applied **Out-Of-Fold (OOF) target encoding** across 5 folds
- Replaced categorical columns with mean target value per category
- Used global mean as fallback for unseen categories
- Prevents data leakage that would inflate validation scores

### 4. Label Encoding
- Converted all remaining text columns to integers using `LabelEncoder`
- Fitted on combined train + test to ensure consistent mappings

### 5. Models Trained

| Model | OOF RMSE | Notes |
|-------|----------|-------|
| LightGBM | 12.8832 | Best performer |
| XGBoost | 12.9757 | Strong second |
| CatBoost | 13.0496 | Dropped — too slow, weakest |

### 6. Ensemble Blending
- Used **SciPy Nelder-Mead optimizer** to find mathematically optimal blend weights
- Forced non-negative weights to avoid negative model contributions
- Final weights: **LGB: 0.787 | XGB: 0.213**

---

## 📈 Results

| Metric | Score |
|--------|-------|
| OOF RMSE (validation) | 12.8759 |
| Public Leaderboard RMSE | 12.85486 |
| **Private Leaderboard RMSE** | **12.76193** |

> ✅ Private score better than public score — confirms model generalizes well and is not overfitting

---

## 🚀 How to Run

### Prerequisites
```bash
pip install pandas numpy lightgbm xgboost catboost scikit-learn scipy
```

### Steps
1. Clone this repository
```bash
git clone https://github.com/YOUR_USERNAME/podcast-listening-time-prediction.git
cd podcast-listening-time-prediction
```

2. Download competition data from Kaggle
```bash
kaggle competitions download -c playground-series-s5e4
unzip playground-series-s5e4.zip
```

3. Run the pipeline
```bash
python solution.py
```

4. Find your submission at `submission.csv`

---

## 💡 Key Learnings

- **Outlier handling matters** — a single row with 78M minute episode length would have destroyed model performance without capping
- **Missing value flags** are features too — the fact that guest popularity is missing (20% of data) is itself a signal
- **Ensemble beats single models** — blending LGB + XGB gave better results than either alone
- **Negative blend weights = warning sign** — CatBoost getting a negative weight revealed it was undertrained compared to other models
- **Private score > Public score** means your model generalizes well — a great sign in any competition

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.12 |
| ML Models | LightGBM, XGBoost, CatBoost |
| Data Processing | Pandas, NumPy |
| ML Utilities | Scikit-learn |
| Optimization | SciPy |
| Environment | Kaggle Notebooks (GPU T4) |

---

## 📬 Connect

**Soujanya Chavan**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/YOUR_PROFILE)
[![Kaggle](https://img.shields.io/badge/Kaggle-Profile-20BEFF)](https://kaggle.com/YOUR_USERNAME)

---

*Part of the Kaggle Playground Series 2025 — a monthly ML challenge series for practicing data science skills*
