#!/usr/bin/python3

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

X, Y = np.loadtxt("pizza.txt", skiprows=1, unpack=True)

def predict(X, w, b):
    return X * w + b

def loss(X, Y, w, b):
    return np.average((predict(X,w,b) - Y) ** 2)

def train(X,Y,iterations,lr):
    w = b = 0
    for i in range(iterations):
        current_loss = loss(X,Y,w,b)
       
        # More complex function than given in book (which only includes the last 4 cases)
        # but marginally more accurate, and converges in less than 1,350 iterations
        # rather than over 1,550
        if i % 1000 == 0:
            print(f"Iteration {i}: w={w:.5f}, b={b:.5f} loss={current_loss:.5f}")

        if loss(X,Y,w + lr, b + lr) < current_loss:
            w = w + lr
            b = b + lr
        elif loss(X,Y,w + lr, b - lr) < current_loss:
            w = w + lr
            b = b - lr
        elif loss(X,Y,w - lr, b + lr) < current_loss:
            w = w - lr
            b = b + lr
        elif loss(X,Y,w - lr, b - lr) < current_loss:
            w = w - lr
            b = b - lr
        elif loss(X,Y,w + lr, b) < current_loss:
            w = w + lr
        elif loss(X,Y,w - lr,b) < current_loss:
            w = w - lr
        elif loss(X,Y,w, b + lr) < current_loss:
            b = b + lr
        elif loss(X,Y,w, b - lr) < current_loss:
            b = b - lr
        else:
            return w,b,i

    raise Exception(f"Unable to converge after {iterations} iterations")

w,b,i = train(X,Y,50000,0.01)
print(f"w={w:.5f}, b={b:.5f} after {i} iterations")
x = 14
y_pred = predict(x,w,b)
print(f"Prediction: x={x}, y={y_pred:.2f}")

sns.set()
plt.xlabel("Reservations")
plt.ylabel("Pizzas")
plt.xlim(0,30)
plt.ylim(0,55)
plt.plot(X,Y,"bo")
xes = np.linspace(0, int(max(X)), int(max(X)))
plt.plot(xes, xes * w + b,color="red")
horiz_x = np.linspace(0,x,x)
horiz_y = np.ones(x) * y_pred
vert_x = np.ones(int(y_pred)) * x
vert_y = np.linspace(0,y_pred,int(y_pred))
plt.plot(horiz_x,horiz_y,color="green")
plt.plot(vert_x,vert_y,color="green")
plt.text(x + 1,y_pred - 5,
    f"Prediction: {y_pred:.1f} pizza sales\nfor {x} reservations")
plt.show()

