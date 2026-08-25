import numpy as np


def normalize_data(x_train, x_test):
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    return x_train, x_test


def add_channel_dimension(x_train, x_test):
    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    return x_train, x_test