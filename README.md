# CODSOFT Data Science Internship — Task 1: Titanic Survival Prediction

## Objective
Build a machine learning model that predicts whether a passenger survived
the Titanic disaster, using features such as age, sex, ticket class, fare,
and family details.

## Dataset
`train.csv` — 891 passenger records with columns including `Survived`
(target), `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Cabin`,
and `Embarked`.

## Approach
1. **EDA** — explored survival rates by sex, class, and age.
2. **Data cleaning**
   - Filled missing `Age` using the median age per (Sex, Pclass) group.
   - Filled missing `Embarked` with the most common port.
   - Dropped `Cabin` (too many missing values), `Name`, `Ticket`,
     `PassengerId`.
3. **Feature engineering**
   - `FamilySize` = SibSp + Parch + 1
   - `IsAlone` = 1 if traveling alone, else 0
   - `Title` extracted from passenger name (Mr, Mrs, Miss, Rare, etc.)
4. **Modeling** — trained and compared:
   - Logistic Regression
   - Random Forest Classifier (final model, best accuracy)
5. **Evaluation** — accuracy, precision/recall/F1, confusion matrix,
   and feature importance.

## Results
| Model | Accuracy |
|---|---|
| Logistic Regression | ~81.0% |
| Random Forest | ~81.6% |

The most influential features were `Sex`, `Title`, `Fare`, and `Pclass` —
consistent with the historical "women and children first" evacuation
pattern and the survival advantage of higher-class passengers.

## Files
- `titanic_survival_prediction.py` — full pipeline (EDA → cleaning →
  feature engineering → training → evaluation)
- `train.csv` — dataset
- `eda_survival_overview.png`, `eda_class_age.png` — EDA charts
- `confusion_matrix_rf.png` — confusion matrix for the Random Forest model
- `feature_importance.png` — feature importance chart

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python titanic_survival_prediction.py
```

## Internship
Completed as Task 1 of the CodSoft Data Science Internship.
#codsoft
