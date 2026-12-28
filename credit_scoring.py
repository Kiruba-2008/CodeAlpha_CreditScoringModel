
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
np.random.seed(42)
data = pd.DataFrame({
"income": np.random.randint(15000,150001,1000),
"credit_score": np.random.randint(300,851,1000),
"loan_amount": np.random.randint(5000,500001,1000),
"existing_debt": np.random.randint(0,100001,1000),
"missed_payments": np.random.randint(0,9,1000),
"employment_years": np.random.randint(0,31,1000)
})
annual_income = data["income"] * 12
score = 0.45*((data["credit_score"]-300)/550)+0.20*(1-data["existing_debt"]/(annual_income+1))+0.15*(1-data["missed_payments"]/8)+0.10*(data["employment_years"]/30)+0.10*(1-data["loan_amount"]/(annual_income+1))
data["eligible"] = (score >= 0.58).astype(int)
data.to_csv("credit_data.csv",index=False)
X = data.drop("eligible",axis=1)
y = data["eligible"]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
model.fit(X_train,y_train)
predictions = model.predict(X_test)
print("CREDIT SCORING MODEL")
print("Model Accuracy:",round(accuracy_score(y_test,predictions)*100,2),"%")
print("Classification Report:")
print(classification_report(y_test,predictions))
print("Confusion Matrix:")
print(confusion_matrix(y_test,predictions))
new_customer = pd.DataFrame([{"income":60000,"credit_score":750,"loan_amount":100000,"existing_debt":20000,"missed_payments":1,"employment_years":5}])
result = model.predict(new_customer)
print("New Customer Prediction:")
if result[0] == 1:
    print("Eligible for Credit")
else:
    print("Not Eligible for Credit")
