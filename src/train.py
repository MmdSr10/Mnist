from src.data_loader import load_mnist
from src.preprocessing import normalize_data
from src.model import build_baseline_model
from src.metrics import plot_training_history

def train_model():
    # Load data
    x_train, y_train, x_test, y_test = load_mnist()

    # Preprocessing
    x_train, x_test = normalize_data(x_train, x_test)

    # Build model
    model = build_baseline_model()

    # Train model
    history = model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1
    )
    
    plot_training_history(
    history,
    "baseline_training.png"
    )

    # Save model
    model.save("models/baseline_model.keras")

    return model, history


if __name__ == "__main__":
    train_model()