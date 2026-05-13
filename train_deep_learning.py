import os
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras


WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(WORKING_DIR, "dataset")
MODEL_DIR = os.path.join(WORKING_DIR, "saved_models")


def load_data(name: str) -> Tuple[np.ndarray, np.ndarray]:
    if name == "diabetes":
        df = pd.read_csv(os.path.join(DATASET_DIR, "diabetes.csv"))
        x = df.drop(columns=["Outcome"]).values
        y = df["Outcome"].values
    elif name == "heart_disease":
        df = pd.read_csv(os.path.join(DATASET_DIR, "heart.csv"))
        x = df.drop(columns=["target"]).values
        y = df["target"].values
    elif name == "parkinsons":
        df = pd.read_csv(os.path.join(DATASET_DIR, "parkinsons.csv"))
        x = df.drop(columns=["status", "name"]).values
        y = df["status"].values
    else:
        raise ValueError(f"Unknown dataset name: {name}")
    return x.astype(np.float32), y.astype(np.float32)


def build_dense_model(input_dim: int) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_tabular_model(dataset_name: str, epochs: int = 30):
    x, y = load_data(dataset_name)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    model = build_dense_model(x_train.shape[1])
    model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=32,
        verbose=1,
    )
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"{dataset_name} test accuracy: {accuracy:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"{dataset_name}_dl.h5")
    model.save(model_path)
    print(f"Saved deep learning model to: {model_path}")


if __name__ == "__main__":
    for ds_name in ["diabetes", "heart_disease", "parkinsons"]:
        train_tabular_model(ds_name, epochs=25)
