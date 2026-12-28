#!/usr/bin/python3

import numpy as np
import gzip
import struct

class Mnist():
    def __init__(self):
        self.datadir = "./code/data/mnist/" 

    def load_images(self, filename):
        with gzip.open(filename, "rb") as f:
            _ignored, n_images, columns, rows = struct.unpack(">IIII", f.read(16))
            #print(f"images: {n_images}, columns: {columns}, rows:{rows}")
            all_pixels = np.frombuffer(f.read(), dtype=np.uint8)

        return all_pixels.reshape(n_images, columns * rows)

    def prepend_bias(self, X):
        return np.insert(X,0,1, axis = 1)

    def load_labels(self, filename):
        with gzip.open(filename, "rb") as f:
            f.read(8)
            all_labels = f.read()

        return np.frombuffer(all_labels, dtype=np.uint8).reshape(-1,1)

    def encode_fives(self,Y):
        return (Y == 5).astype(int)

    def get_Xtrain(self):
        images = self.load_images(f"{self.datadir}train-images-idx3-ubyte.gz")
        return self.prepend_bias(images)

    def get_Xtest(self):
        images = self.load_images(f"{self.datadir}t10k-images-idx3-ubyte.gz")
        return self.prepend_bias(images)

    def get_Ytrain(self):
        labels = self.load_labels(f"{self.datadir}train-labels-idx1-ubyte.gz")
        return self.encode_fives(labels)

    def get_Ytest(self):
        labels = self.load_labels(f"{self.datadir}t10k-labels-idx1-ubyte.gz")
        return self.encode_fives(labels)

if __name__ == "__main__":
    nr = NumberRecognition()

    Y_train = nr.encode_fives(nr.load_labels("./code/data/mnist/train-labels-idx1-ubyte.gz"))

    X_test = nr.prepend_bias(nr.load_images("./code/data/mnist/t10k-images-idx3-ubyte.gz"))
    Y_test = nr.encode_fives(nr.load_labels("./code/data/mnist/t10k-labels-idx1-ubyte.gz"))

    print(X_train[1,75:150])
    print(X_test.shape)
