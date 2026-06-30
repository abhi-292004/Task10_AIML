import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from sklearn.model_selection import RandomizedSearchCV

# Load Dataset
df = pd.read_csv("data/titanic.csv")

print("\nDataset Shape:")
print(df.shape)

# Edge Case Handling
if df.empty:
    raise Exception("Dataset is empty")

# Drop unnecessary columns
drop_cols = ['PassengerId','Name','Ticket','Cabin']
for col in drop_cols:
    if col in df.columns:
        df.drop(col,axis=1,inplace=True)

# Encode categorical features
df['Sex'] = df['Sex'].map({'male':0,'female':1})
df['Embarked'] = df['Embarked'].fillna('S')
df = pd.get_dummies(df,columns=['Embarked'])

# Handle missing values
imputer = SimpleImputer(strategy='median')

X = df.drop('Survived',axis=1)
y = df['Survived']

X = pd.DataFrame(
    imputer.fit_transform(X),
    columns=X.columns
)

# Split
X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

####################################
# BASELINE MODEL
####################################

baseline = LogisticRegression(max_iter=1000)

baseline.fit(X_train,y_train)

baseline_pred = baseline.predict(X_test)

baseline_acc = accuracy_score(y_test,baseline_pred)

print("\nBaseline Accuracy:")
print(baseline_acc)

####################################
# RANDOM FOREST MODEL
####################################

params = {
    'n_estimators':[100,200,300],
    'max_depth':[5,10,15,None],
    'min_samples_split':[2,5,10],
    'min_samples_leaf':[1,2,4]
}

rf = RandomForestClassifier(random_state=42)

search = RandomizedSearchCV(
    rf,
    params,
    n_iter=10,
    cv=5,
    scoring='accuracy',
    random_state=42
)

search.fit(X_train,y_train)

best_model = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

####################################
# TEST VERIFICATION
####################################

pred = best_model.predict(X_test)

acc = accuracy_score(y_test,pred)

print("\nTuned Accuracy:")
print(acc)

print("\nClassification Report:")
print(classification_report(y_test,pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test,pred))

####################################
# FEATURE IMPORTANCE
####################################

importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
)

importance.sort_values().tail(10).plot(
    kind='barh'
)

plt.title("Feature Importance")
plt.tight_layout()
plt.savefig(
    "screenshots/feature_importance.png"
)

####################################
# SAVE MODEL
####################################

joblib.dump(best_model,"model.pkl")

####################################
# RESULT SUMMARY
####################################

print("\n==============")
print("RESULT SUMMARY")
print("==============")
print("Baseline:",baseline_acc)
print("Tuned:",acc)

if acc > baseline_acc:
    print("Validated Improvement Achieved")
else:
    print("No Significant Improvement")