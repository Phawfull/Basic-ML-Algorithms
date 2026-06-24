#predicts a category


import numpy as np
from sklearn.linear_model import LogisticRegression

hours = np.array([1, 2, 3, 4, 5, 6])

X = hours.reshape(-1, 1)  #converting it from 1D to 2D.

y = np.array([0, 0, 0, 1, 1, 1])

model = LogisticRegression()

model.fit(X, y)   #learns that studyhours --> Pass/FAIL

prediction = model.predict([[4.5]])   #gives an output like [[0.18 0.82]] means 18% fail and 82% passsDe

print("Prediction:", prediction[0])   #as sckit learn returns an array, it shows the 0th index.