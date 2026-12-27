#!/usr/bin/python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns

X, Y = np.loadtxt("pizza.txt", skiprows=1, unpack=True)

def predict(X, w, b):
    return X * w + b

def loss(X, Y, w, b):
    return np.average((predict(X,w,b) - Y) ** 2)

def gradient_x(X,Y, w, b):
    return 2 * np.average(X * (predict(X,w,b) - Y))

def gradient_b(X,Y, w, b):
    return 2 * np.average(predict(X,w,b) - Y)

def train(X,Y,iterations,lr):
    w = b = 0
    for i in range(iterations):
        last_loss = loss(X,Y,w,b)
        #if i % 100 == 0:
        print(f"Iteration {i}: w={w:.5f}, b={b:.5f}, loss={loss(X,Y,w,b):.5f}")
        w -= gradient_x(X,Y,w,b) * lr
        b -= gradient_b(X,Y,w,b) * lr

        #if abs(loss(X,Y,w,b) - last_loss) < 0.001:
    return w,b,i


    #raise Exception("Failed to converge after {iterations} iterations")
       




w,b,i = train(X,Y,100,0.004)
print(f"w={w:.5f}, b={b:.5f} after {i} iterations")
x = 20
y_pred = predict(x,w,b)
print(f"Prediction: x={x}, y={y_pred:.2f}")

MESH = 20

sns.set(rc={"axes.facecolor": "white", "figure.facecolor":"white"})
bs = np.linspace(-200,100,MESH)
ws = np.linspace(-20,20,MESH)
W,B = np.meshgrid(ws,bs)
ls = np.array([loss(X,Y,w,b) for w,b in zip(np.ravel(W),np.ravel(B))])
L = ls.reshape(MESH,MESH)
fig,ax = plt.subplots(subplot_kw={"projection":"3d"})
ax.set_xlabel("W")
ax.set_ylabel("B")
ax.set_zlabel("L")
ax.plot_surface(W,B,L,cmap=cm.copper_r,linewidth=1,antialiased=True)
plt.show()
