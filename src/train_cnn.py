from src.data_loader import load_mnist
from src.preprocessing import normalize_data, add_channel_dimension
from src.cnn_model import build_cnn_model
from src.metrics import plot_training_history

def train_cnn():
    # Load data
    x_train, y_train, x_test, y_test = load_mnist()

    # Normalize pixel values
    x_train, x_test = normalize_data(x_train, x_test)

    # Add channel dimension
    x_train, x_test = add_channel_dimension(x_train, x_test)

    # Build model
    model = build_cnn_model()

    # Train model
    history = model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1
    )

    history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1
)

    plot_training_history(
        history,
        "cnn_training.png"
    )
    # Save model
    model.save("models/cnn_model.keras")

    return model, history


if __name__ == "__main__":
    train_cnn()