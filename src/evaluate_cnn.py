import keras
from src.metrics import plot_confusion_matrix
from src.data_loader import load_mnist
from src.preprocessing import normalize_data, add_channel_dimension


def evaluate_cnn():
    # Load data
    _, _, x_test, y_test = load_mnist()

    # Preprocessing
    _, x_test = normalize_data(x_test, x_test)
    _, x_test = add_channel_dimension(x_test, x_test)

    # Load trained CNN
    model = keras.models.load_model("models/cnn_model.keras")

    # Evaluate
    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=1
    )
    predictions = model.predict(x_test, verbose=0)

    predicted_labels = predictions.argmax(axis=1)

    plot_confusion_matrix(
        y_test,
        predicted_labels,
        "cnn_confusion_matrix.png"

    )
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    evaluate_cnn()