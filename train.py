import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import LabelEncoder
df = pd.read_csv(r"D:\HR-Employee Attrition.csv")
df.head()
df.describe()
df.shape
df.columns
df.info()
df.dtypes
cat_columns=['Attrition','BusinessTravel','EducationField','Department','Gender','JobRole','MaritalStatus','Over18','OverTime']
df[cat_columns] = df[cat_columns].astype('category')
df.drop_duplicates()
df.isnull().sum()
df.isnull().sum().sum()
df.columns
label_encoder = LabelEncoder()
for column in df.columns:
    df[column] = label_encoder.fit_transform(df[column])

# Show the transformed data
print(df.head())
X = df.drop('Attrition', axis=1)   # features
y = df['Attrition']                # target


X = pd.get_dummies(X, drop_first=True)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=5000)
model
# Initialize RFE (select top 10 features)
rfe = RFE(estimator=model, n_features_to_select=10)
rfe.fit(X_train, y_train)

# Get selected features
selected_features = X.columns[rfe.support_]
print("Selected features:")
print(selected_features)

print("Shape before feature elimination:", X.shape)


from sklearn.svm import SVC

svc = SVC(kernel='rbf', random_state=42)
svc.fit(X_train[selected_features], y_train)

y_pred_SVC= svc.predict(X_test[selected_features])

acc = accuracy_score(y_test, y_pred_SVC)
cr = classification_report(y_test, y_pred_SVC)
cm = confusion_matrix(y_test, y_pred_SVC)

# Print results
print("\n SVC Accuracy Score:", acc)
print("\n Classification Report:\n", cr)
print("\n Confusion Matrix:\n", cm)
import joblib

joblib.dump(svc,"svc_model.pkl")

loaded_model = joblib.load("svc_model.pkl")
joblib.dump(label_encoder ,"label_encoder.pkl")
loaded_model = joblib.load("label_encoder.pkl")