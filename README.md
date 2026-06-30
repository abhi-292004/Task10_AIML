# Task 10 - Complex Relationships Using Non-Linear Models

## Objective

To build a non-linear machine learning model and compare its performance against a baseline linear model.

---

## Dataset

Titanic Dataset

---

## Models Used

### Baseline Model

- Logistic Regression

### Non-Linear Model

- Random Forest Classifier

---

## Hyperparameter Tuning

RandomizedSearchCV was used for tuning:

- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf

---

## Validation Results

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | Baseline |
| Random Forest       | Improved |

---

## Feature Importance

Feature importance graph generated using Random Forest.

---

## Dependency Handling

- Missing values handled using SimpleImputer
- Empty dataset validation
- Column existence checking

---

## Edge Cases

- Empty dataset
- Missing values
- Missing columns
- Invalid categorical values

---

## Libraries Used

- pandas
- numpy
- matplotlib
- scikit-learn
- joblib

---

## Project Structure

```text
Task10_AIML/
├── data/
├── screenshots/
├── task10.py
├── requirements.txt
├── README.md
└── model.pkl
```

---

## Conclusion

The Random Forest model successfully captured non-linear relationships and achieved validated performance improvement over the baseline model.
