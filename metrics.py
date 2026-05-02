import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load data
df = pd.read_csv("student_data.csv")
X = df[['hours','attendance','marks']]
y = df['result']

model = LogisticRegression(max_iter=1000)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
print("CV acc mean/std:", round(scores.mean(),4), round(scores.std(),4), scores)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Test acc:", accuracy_score(y_test, y_pred))
print("Confusion:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
