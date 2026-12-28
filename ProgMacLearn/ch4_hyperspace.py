#!/usr/bin/python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns
import pandas as pd

def predict(X, w):
    return np.matmul(X, w)

def print_prediction(res,temp,tour,w):
    pred = predict([1, res, temp, tour], w)
    print(f"For reservations={res}, temperature={temp}, tourists={tour}:",
        f"{pred[0]:.2f} pizza sales predicted")

def loss(X, Y, w):
    return np.average((predict(X,w) - Y) ** 2)

def gradient_x(X,Y, w):
    return 2 * np.matmul(X.T, predict(X,w) - Y) / X.shape[0]

def train(X,Y,iterations,lr):
    w = np.zeros((X.shape[1],1))
    for i in range(iterations):
        last_loss = loss(X,Y,w)
        if i % 10000 == 0:
            print(f"Iteration {i}: w={np.round(w.T,5)}, loss={loss(X,Y,w):.5f}")
        w -= gradient_x(X,Y,w) * lr

        #if abs(loss(X,Y,w) - last_loss) < 0.001:
    return w,i


    #raise Exception("Failed to converge after {iterations} iterations")
       



#data = np.loadtxt("pizza_3_vars.txt", skiprows=1, unpack=True)
#data = np.loadtxt("life-expectancy-without-country-names.txt", skiprows=1, unpack=True)

data = pd.read_table("life-expectancy.txt",sep="[ ]{2,}",engine="python")

#X = data[0:-1,:].T
X = data[["Pollution","Healthcare","Water"]].to_numpy()
# add a column of ones, to accommodate the bias
X = np.column_stack((np.ones(X.shape[0]),X))
#Y = data[-1,:].reshape(-1,1)
Y = data["Life"].to_numpy().reshape(-1,1)

w,i = train(X,Y,1000000,0.0001)
print(f"w={np.round(w.T,5)}, after {i} iterations")

data["PredictedLife"] = data.apply(lambda x:
        round(predict(np.array([1,x["Pollution"],x["Healthcare"],x["Water"]]),w)[0],2),
        1
)
data["PredictionDiff"] = data.apply(lambda x:
    round(x["PredictedLife"] - x["Life"],2),
    1
)
print(data.head())
data.to_pickle("life-expectancy-df.pickle")

# Slurp data file with countries, and split on newlines
#with open("life-expectancy.txt","r") as f:
#    countries = f.read().split(chr(10))
#
#for i in range(1,11):
#    data = re.split(" +",countries[i])
#    inputs = np.array([1, float(data[1]), float(data[2]), float(data[3])])
#    print(f"Country: {data[0]}, Predicted: {np.round(predict(inputs,w),2)[0]}, Actual: {float(data[4]):.2f}")
#
