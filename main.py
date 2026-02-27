import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.linear_model import Ridge,Lasso

import warnings
warnings.filterwarnings("ignore")

#loading dataset 
data_path=os.path.join("data","train.csv")
df=pd.read_csv(data_path)
print("Initial Shape:",df.shape)

#basic cleaning
df=df.drop(columns=['Alley','PoolQC','Fence','MiscFeature'],errors='ignore')
df=df.fillna(df.median(numeric_only=True))
df=df.fillna("None")

#One Hot encoding
df=pd.get_dummies(df,drop_first=True)

#Separate features and target
X=df.drop("SalePrice",axis=1)
y=df["SalePrice"]

#Train test split
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)

#Feature Scaling
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

#main linear regression(normal equation from scratch)
#add bias column
X_b=np.c_[np.ones((X_train_scaled.shape[0], 1)), X_train_scaled]
y_np=y_train.values.reshape(-1,1)

# Normal Equation
w = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y_np

# Prediction
X_test_b=np.c_[np.ones((X_test_scaled.shape[0], 1)), X_test_scaled]
y_pred=X_test_b@w

print("Linear Regression R2:", r2_score(y_test, y_pred))
print("Linear Regression RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

#Ridge Regression
ridge = Ridge(alpha=10)
ridge.fit(X_train_scaled, y_train)

y_pred_ridge = ridge.predict(X_test_scaled)

print("Ridge R2:", r2_score(y_test, y_pred_ridge))
print("Ridge RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_ridge)))

#Lasso Regression
lasso = Lasso(alpha=0.01)
lasso.fit(X_train_scaled, y_train)

y_pred_lasso = lasso.predict(X_test_scaled)

print("Lasso R2:", r2_score(y_test, y_pred_lasso))
print("Lasso RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lasso)))

#results saved
results = {
    "Linear_R2": r2_score(y_test, y_pred),
    "Ridge_R2": r2_score(y_test, y_pred_ridge),
    "Lasso_R2": r2_score(y_test, y_pred_lasso)
}

results_df = pd.DataFrame([results])
results_df.to_csv("results.csv", index=False)

print("Results saved to results.csv")