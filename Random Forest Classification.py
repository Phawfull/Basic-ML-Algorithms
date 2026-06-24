import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = {
    "hours": [1, 2, 3, 4, 5, 6],
    "attendance": [60, 65, 70, 80, 85, 90],
    "pass": [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[["hours", "attendance"]]
y = df["pass"]

model = RandomForestClassifier()  #its basically the same thing its just rather than creating 1 tree,
                                  #It creates multiple trees which do the same thing. So multiple models
                                  # create a stronger result than 1 tree.
                                  # then the majority of the value which comes from these trees is selected.


model.fit(X, y)

prediction = model.predict([[4, 75]])

print("Prediction:", prediction[0])