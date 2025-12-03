import os
import zipfile
import warnings

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.applications import EfficientNetB0

# --- Configuration ---
DATA_DIR = "brain-tumor-data"
MODEL_SAVE_PATH = "brain_tumor_model.h5"              # final model file
BEST_MODEL_SAVE_PATH = "best_brain_tumor_model.h5"    # checkpoint
IMAGE_SIZE = (224, 224)                               # input size
BATCH_SIZE = 32
EPOCHS = 25


def setup_dataset():
    """
    Checks for the dataset locally. If not found, it attempts to download and extract it from Kaggle.
    """
    if os.path.exists(DATA_DIR) and os.path.isdir(DATA_DIR):
        print(f"✅ Found local dataset at '{DATA_DIR}'. Skipping download.")
        return True

    print(f"📂 Local dataset not found. Attempting to download from Kaggle...")

    try:
        import kaggle

        print("🔑 Authenticating with Kaggle...")
        kaggle.api.authenticate()

        print("⬇️ Downloading dataset from Kaggle (this may take a moment)...")
        kaggle.api.dataset_download_files(
            "masoudnickparvar/brain-tumor-mri-dataset",
            path=DATA_DIR,
            unzip=False,
        )

        zip_path = os.path.join(DATA_DIR, "brain-tumor-mri-dataset.zip")
        print(f"📦 Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)

        os.remove(zip_path)
        print("✅ Dataset downloaded and extracted successfully.")
        return True

    except ImportError:
        print("❌ Kaggle library not found. Please run 'pip install kaggle'.")
        return False
    except Exception as e:
        print(f"❌ An error occurred with the Kaggle API: {e}")
        print("💡 Please ensure your 'kaggle.json' is set up correctly if you need to download the data.")
        return False


def build_model(num_classes: int) -> tf.keras.Model:
    """
    Builds an EfficientNetB0-based model (no pretrained weights, to avoid shape mismatch).
    Uses RGB input (3 channels).
    """
    base_model = EfficientNetB0(
        weights=None,  # IMPORTANT: no ImageNet weights -> no shape mismatch
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    )

    # We train the whole thing since we're not using pretrained weights
    base_model.trainable = True

    model = Sequential(
        [
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.3),
            Dense(256, activation="relu"),
            BatchNormalization(),
            Dropout(0.4),
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_model():
    """
    Trains the model on the brain tumor dataset.
    """
    # Suppress noisy protobuf / TF warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    if not setup_dataset():
        print("🛑 Halting execution because the dataset is not available.")
        return

    print("\n🧠 Starting model training process...")

    # --- Data Generators ---
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_dir = os.path.join(DATA_DIR, "Training")
    test_dir = os.path.join(DATA_DIR, "Testing")

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        color_mode="rgb",  # force 3-channel images
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        color_mode="rgb",  # force 3-channel images
    )

    # Class names
    class_indices = train_generator.class_indices
    class_names = sorted(class_indices, key=class_indices.get)
    num_classes = len(class_names)
    print(f"Found classes: {class_names}")

    # --- Build model ---
    model = build_model(num_classes)
    model.summary()

    # --- Callbacks ---
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        verbose=1,
    )

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        BEST_MODEL_SAVE_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    # --- Train ---
    print("\n🚀 Training model...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=test_generator,
        callbacks=[early_stop, reduce_lr, checkpoint],
    )

    # --- Save final model ---
    print(f"\n💾 Saving trained model to {MODEL_SAVE_PATH}...")
    model.save(MODEL_SAVE_PATH)
    print("✅ Model saved successfully!")
    print(f"⭐ Best checkpoint also saved as: {BEST_MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_model()
