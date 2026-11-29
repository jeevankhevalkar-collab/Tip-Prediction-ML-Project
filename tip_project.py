import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 1. LOAD DATA

df = sns.load_dataset("tips")

X = df.drop(columns=["tip"])
y = df["tip"]


# 2. TRAIN TEST SPLIT

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=45
)

# 3. SEPARATE CATEGORICAL AND NUMERICAL


cat_columns = ["sex", "smoker", "day", "time"]

cat_xtrain = x_train[cat_columns]
cat_xtest = x_test[cat_columns]

num_xtrain = x_train.drop(columns=cat_columns)
num_xtest = x_test.drop(columns=cat_columns)


# 4. ONE HOT ENCODING

encoder = OneHotEncoder(handle_unknown="ignore")

cat_train_encoded = encoder.fit_transform(cat_xtrain)
cat_test_encoded = encoder.transform(cat_xtest)

cat_train_encoded = pd.DataFrame(
    cat_train_encoded.toarray(),
    columns=encoder.get_feature_names_out(),
    index=x_train.index,
)

cat_test_encoded = pd.DataFrame(
    cat_test_encoded.toarray(),
    columns=encoder.get_feature_names_out(),
    index=x_test.index,
)


# 5. SCALING

scaler = StandardScaler()

num_train_scaled = pd.DataFrame(
    scaler.fit_transform(num_xtrain), columns=num_xtrain.columns, index=x_train.index
)

num_test_scaled = pd.DataFrame(
    scaler.transform(num_xtest), columns=num_xtest.columns, index=x_test.index
)


# 6. COMBINE DATA

new_train = pd.concat([cat_train_encoded, num_train_scaled], axis=1)

new_test = pd.concat([cat_test_encoded, num_test_scaled], axis=1)


# 7. REGRESSION MODELS

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Decision Tree": DecisionTreeRegressor(random_state=45),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=45),
    "Gradient Boosting": GradientBoostingRegressor(random_state=45),
    "SVR": SVR(),
    "KNN": KNeighborsRegressor(),
}

# 8. MODEL COMPARISON

results = []

best_model = None
best_model_name = ""
best_r2 = -np.inf

for name, model in models.items():
    model.fit(new_train, y_train)

    y_pred = model.predict(new_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results.append({"Model": name, "R2 Score": r2, "MAE": mae, "RMSE": rmse})

    print("\nModel:", name)
    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_model_name = name

# 9. RESULTS

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.sort_values("R2 Score", ascending=False))

print("\nBEST MODEL:", best_model_name)
print("BEST R2:", round(best_r2, 4))


# 10. SAVE MODEL, ENCODER, SCALER

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

joblib.dump(best_model, os.path.join(BASE_DIR, "best_tips_model.pkl"))

joblib.dump(encoder, os.path.join(BASE_DIR, "tips_encoder.pkl"))

joblib.dump(scaler, os.path.join(BASE_DIR, "tips_scaler.pkl"))

print("\nAll files saved successfully!")


# 11. TEST PREDICTIONS

print("\nActual Values:")
print(y_test.head(10).values)

print("\nPredicted Values:")
print(best_model.predict(new_test.head(10)))
