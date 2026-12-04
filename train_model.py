import numpy as np
import pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split
df = pd.read_csv('house_data.csv')
x=df.drop(columns='Price')
y=df['Price']
x_train,x_test,y_train,y_test = train_test_split(x,y,random_state=42,test_size=0.2)
numerical_columns = [
    "Area",
    "Bedrooms",
    "Bathrooms",
    "Age"
]

categorical_columns = [
    "Location"
]


preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(),categorical_columns)
    ]
)



pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", RandomForestRegressor(n_estimators=100,random_state=42))
    ]
)

pipeline.fit(x_train,y_train)
print("Model trained Successfully!!")
y_pred = pipeline.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("MAE:", mae)

print("R2 Score:", r2)

with open("house_pipeline.pkl", "wb") as file:

    pickle.dump(pipeline, file)

print("Pipeline exported successfully!")
