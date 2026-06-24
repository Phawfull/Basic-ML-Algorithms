import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np


def main():
    df = pd.read_csv("data/Housing.csv")    #create dataframe and read a file with data

    df = pd.get_dummies(df, drop_first=True)   #converts data like "yes no" "unfurnished furnished" into 0,1
                                            # 0 0 = furnished, 0 1 = unfurnished, 1 0 = semi furnished
    X = df.drop(columns=["price"])   #dropping price from (x) set as it will become the output(y)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(    #MAKING so that test data is 20% of the total data.
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)   #trains the model

    predictions = model.predict(X_test)   #predicts the housing prices from the test split.

    r2 = r2_score(y_test, predictions)   #checks how accurate the model is from the
                                        # predictions and the actual Y set.
                                        # 1.0 = perfect, 0.7 = good, 0.5 = okay, 0.0 = Just guessing the average.
                                        # below 0 is terrible.
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
                                        # RMSE means root mean square error
                                        # error = actual - predicted. 
    print(f"R² Score : {r2:.2f}")
    print(f"RMSE     : {rmse:,.0f}")

    print("\nSample Predictions:")
    print(f"{'Actual':>12}  {'Predicted':>12}")

    for actual, pred in zip(y_test.values[:5], predictions[:5]):
        print(f"{actual:>12,.0f}  {pred:>12,.0f}")