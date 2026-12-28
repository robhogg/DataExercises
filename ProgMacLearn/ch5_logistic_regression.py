#!/usr/bin/python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns
import pandas as pd

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def forward(X, w):
    return sigmoid(np.matmul(X, w))

def classify(X,w):
    return np.round(forward(X,w))

def mse_loss(X, Y, w):
    return np.average((forward(X,w) - Y) ** 2)

def loss(X, Y, w):
    Y_hat = forward(X,w)
    first_term = Y * np.log(Y_hat)
    second_term = (1 - Y) * np.log(1 - Y_hat)
    return -np.average(first_term + second_term)

def gradient(X,Y, w):
    return np.matmul(X.T, forward(X,w) - Y) / X.shape[0]

def train(X,Y,iterations,lr):
    w = np.zeros((X.shape[1],1))
    for i in range(iterations):
        last_loss = loss(X,Y,w)
        if i % 10000 == 0:
            print(f"Iteration {i}: w={np.round(w.T,5)}, loss={loss(X,Y,w):.5f}")
        w -= gradient(X,Y,w) * lr

        #if abs(loss(X,Y,w) - last_loss) < 0.001:
    return w,i


    #raise Exception("Failed to converge after {iterations} iterations")
       
def test(X,Y,w):
    total_examples = X.shape[0]
    correct_results = np.sum(classify(X,w) == Y)
    percent = round(correct_results * 100 / total_examples,2)
    print(f"{correct_results} out of {total_examples}: {percent}%")



data = pd.read_table("police.txt",sep="[ ]{2,}",engine="python")

input_columns = ["Reservations","Temperature","Tourists"]

X = data[input_columns].to_numpy()
## add a column of ones, to accommodate the bias
X = np.column_stack((np.ones(X.shape[0]),X))
Y = data["Police"].to_numpy().reshape(-1,1)

w,i = train(X,Y,1000000,0.0001)
print(f"w={np.round(w.T,5)}, after {i} iterations")

test(X,Y,w)

data["PredictedPolice"] = data.apply(lambda x:
        int(classify(np.array([1,x["Reservations"],x["Temperature"],x["Tourists"]]),w)[0]),
        1
)
print(data.head())

data.to_pickle("police-df.pickle")
