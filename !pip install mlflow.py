!pip install mlflow
# Import Necessary Libraries
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
# Load Dataset
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Initialize and train the model
model = LinearRegression()
model.fit(X_train, y_train)
# Predict and evaluate the model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
# Start an MLflow run
mlflow.start_run()
# Log parameters and metrics to MLflow
mlflow.log_param("model_type", "LinearRegression")
mlflow.log_metric("mse", mse)
# Save the model to MLflow
mlflow.sklearn.log_model(model, "model")
# End the MLflow run
mlflow.end_run()
print(f"MLflow Run Complete. MSE: {mse}")