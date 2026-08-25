from src.data_loader import load_mnist
from src.preprocessing import normalize_data


def test_normalization():
    x_train, y_train, x_test, y_test = load_mnist()

    x_train, x_test = normalize_data(x_train, x_test)

    print("Data type:", x_train.dtype)
    print("Minimum pixel value:", x_train.min())
    print("Maximum pixel value:", x_train.max())
    print("Training shape:", x_train.shape)


if __name__ == "__main__":
    test_normalization()