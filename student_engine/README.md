# Student Early-Warning & Intervention Engine
Semester project #1 (AI-Based Student Performance Predictor), extended into a full decision-support system.

## Quick start (from the project root, nothing else to configure)
```powershell
python run.py            # IntelliRAG: backend + app, opens http://localhost:8501
python run.py --classic  # original Student Early-Warning app
python run.py --test     # run all tests
```
Or double-click `run.bat`. The first run creates the virtual environment and installs requirements.
Put your `XAI_API_KEY` in `Rag_system/backend/.env` to enable answer generation.

## Problem statement
Teachers usually learn that a student is struggling only after final results. This project predicts a
student's performance band (Poor / Average / Good) early, explains the prediction, forecasts the next
term, and recommends the smallest changes that would lift the student to the next band.

## Objectives
1. Classify students from previous marks, attendance, assignment score and weekly study hours.
2. Compare three AI approaches: rule-based expert system, KNN (written from scratch), and an ensemble.
3. Forecast the next-term score from term history.
4. Explain each prediction and suggest interventions.
5. Find the cheapest "path to the next level" (what-if optimizer).

## What makes it different from a basic predictor
| Feature | Where |
|---|---|
| KNN implemented in pure NumPy (distance-weighted voting) | `models.py` |
| Ensemble blending rule-based + KNN probabilities | `models.py` |
| Trend forecasting (least-squares) per student | `models.py` |
| Explainability: gap vs. high performers in SDs | `advisor.py` |
| Path-to-next-level search over feature changes | `advisor.py` |
| At-risk watchlist (risk probability + falling trend) | `app.py` |
| 5-fold cross-validation, confusion matrices, per-class recall | `evaluation.py` |

## Requirement checklist
| Component | Implementation |
|---|---|
| Python | functions, loops, conditions, CSV upload/file handling |
| OOP | `MinMaxScaler`, `RuleBasedClassifier`, `KNNClassifier`, `EnsembleClassifier`, `TrendForecaster` |
| NumPy | distances, argsort voting, polyfit, simulation |
| Pandas | dataset generation, group statistics, ranking, filtering |
| Matplotlib | 5 charts (`charts.py`): distribution, scatter, trend+forecast, confusion matrices, model comparison |
| AI | rule-based system, KNN classifier, ensemble, forecaster |
| Interface | Streamlit (`app.py`) with 4 tabs |
| Evaluation | `tests/test_project.py` (7 tests), accuracy, k-fold CV |

## Methodology
Synthetic cohort (seeded, reproducible) with four terms of history. The label comes from a hidden
weighted score plus noise, so models must recover the pattern. Data is split 75/25; models are fit on
train and scored on test.

## Run
```
pip install numpy pandas matplotlib streamlit
python -m unittest discover tests
streamlit run app.py
```

## Results (seed 42, 300 students, test split)
Rule-based ~85%, KNN ~81%, Ensemble ~84%. The rule baseline scores high because the data was generated
from a similar formula; KNN needs no knowledge of that formula. Re-run the app's Model lab tab for exact numbers.

## Limitations
- Data is synthetic; real results would need real records and fairness review.
- Predictions are decision support, not a replacement for teacher judgement.
- Path-to-next-level assumes features can change independently, which is not always true.
- KNN is O(n) per prediction and does not scale to very large cohorts.
