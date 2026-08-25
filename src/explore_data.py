import matplotlib.pyplot as plt

from src.data_loader import load_mnist


def explore_data():
    x_train, y_train, x_test, y_test = load_mnist()

    print("Training data shape:", x_train.shape)
    print("Training labels shape:", y_train.shape)

    print("Test data shape:", x_test.shape)
    print("Test labels shape:", y_test.shape)

    print("Unique labels:", set(y_train))

    # Display sample images
    plt.figure(figsize=(10, 5))

    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title(f"Label: {y_train[i]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    explore_data()