#!/usr/bin/python3

import numpy as np
import mnist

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
        if i % 10 == 0:
            print(f"Iteration {i}: loss={loss(X,Y,w):.5f}")
        w -= gradient(X,Y,w) * lr

        #if abs(loss(X,Y,w) - last_loss) < 0.001:
    return w,i


    #raise Exception("Failed to converge after {iterations} iterations")
       
def test(X,Y,w):
    total_examples = X.shape[0]
    correct_results = np.sum(classify(X,w) == Y)
    percent = round(correct_results * 100 / total_examples,2)
    print(f"{correct_results} out of {total_examples}: {percent}%")



data = mnist.Mnist()
Xtrain = data.get_Xtrain()
Ytrain = data.get_Ytrain()

Xtest = data.get_Xtest()
Ytest = data.get_Ytest()
## add a column of ones, to accommodate the bias

w,i = train(Xtrain,Ytrain,100,0.00001)
#print(f"w={np.round(w.T,5)}, after {i} iterations")

test(Xtest,Ytest,w)
