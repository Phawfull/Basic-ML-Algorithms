import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = {
    "hours": [1, 2, 3, 4, 5, 6],
    "attendance": [60, 65, 70, 80, 85, 90],
    "pass": [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[["hours", "attendance"]]
y = df["pass"]

model = DecisionTreeClassifier()

model.fit(X, y)  #understands how to relate X to Y, which is hours and attendence to pass or fail,
                #it learns that stuff like attendence over 75% leads to pass and hours over 3 leads to pass.

prediction = model.predict([[4, 75]])  #we give model a new student which has 4 hours of and 75% and it predicts
                                       # if he passes or not.

print("Prediction:", prediction[0])  #as sckit learn returns an array, it shows the 0th index.