import pandas as pd
df = pd.read_csv(r"C:\roll number 35\java\archive\train_and_test2.csv")
print(df.columns)
print(df.head())
print(df.shape)
# Drop all the useless zero columns
zero_cols = [col for col in df.columns if 'zero' in col]
df = df.drop(columns=zero_cols)
df = df.rename(columns={'2urvived': 'Survived'})
print(df.columns)
print(df.head())
print(df.isnull().sum())
print(df.shape)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
X = df.drop(['Passengerid', 'Survived'], axis=1)
y = df['Survived']
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
preds = model.predict(X_val)
print("Accuracy:", accuracy_score(y_val, preds))