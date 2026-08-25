import keras
from keras import layers


def build_cnn_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),

        layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        layers.Flatten(),

        layers.Dense(64, activation="relu"),

        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model