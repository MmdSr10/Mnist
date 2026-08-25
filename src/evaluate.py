import keras
from src.metrics import plot_confusion_matrix
from src.data_loader import load_mnist
from src.preprocessing import normalize_data


def evaluate_model():
    # Load data
    _, _, x_test, y_test = load_mnist()

    # Preprocessing
    _, x_test = normalize_data(x_test, x_test)

    # Load trained model
    model = keras.models.load_model("models/baseline_model.keras")

    # Evaluate model
    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=1
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # Make predictions
    predictions = model.predict(x_test, verbose=0)

    predicted_labels = predictions.argmax(axis=1)

    plot_confusion_matrix(
    y_test,
    predicted_labels,
    "baseline_confusion_matrix.png"
    )
    
    return y_test, predicted_labels


if __name__ == "__main__":
    evaluate_model()