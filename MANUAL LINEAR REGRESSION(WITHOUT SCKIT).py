import numpy as np
import numpy as pd
import matplotlib.pyplot as plt
import pandas as pd

df= pd.read_csv("https://raw.githubusercontent.com/FutrCamp/Machine-Learning/main/Supervised%20Machine%20Learning/Datasets/data_1d.csv", names=["x","y"])


X = np.array(df["x"])
Y = np.array(df["y"])


denominator = X.dot(X) - X.mean()*X.sum()
M = (X.dot(Y) - Y.mean()*X.sum())/denominator
B = (Y.mean()*X.dot(X) - X.mean()*X.dot(Y))/denominator

Prediction_Func= M*X+B
plt.scatter(X,Y)
plt.plot(X,Prediction_Func, color='red')
plt.show()

d1= Y-Prediction_Func
d2= Y-Y.mean()
R2= 1-d1.dot(d1)/d2.dot(d2)
print("R Squared Error is:", R2)
