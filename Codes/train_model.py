# NOTE (Dec 2026): the recommended script is now Codes/train.py (see README.md).
# This file is kept for reference, with its shuffling bug fixed: it used to read
# the photos class by class and shuffle only inside a 512-photo window, so each
# epoch showed one class after another and the model favoured the last classes.
from collections import Counter
from pathlib import Path
import json
import tensorflow as tf

project = Path(__file__).resolve().parent.parent
roots = [
    project / "Datasets" / "Chilli_Cleaned",
    project / "Datasets" / "Rice_Cleaned_Complete",
    project / "Datasets" / "PlantVillage_Cleaned",
]
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_size = (224, 224)
batch_size = 32
epochs = 5
autotune = tf.data.AUTOTUNE

for root in roots:
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}")
    for split in ("train", "valid", "test"):
        if not (root / split).is_dir():
            raise SystemExit(f"Missing split folder: {root / split}")

classes_by_root = {}
all_classes = []

for root in roots:
    classes = sorted(
        p.name for p in (root / "train").iterdir() if p.is_dir()
    )
    classes_by_root[root] = classes
    all_classes.extend(classes)

if len(all_classes) != len(set(all_classes)):
    raise SystemExit("Two datasets use the same class folder name.")

class_names = sorted(all_classes)
class_to_index = {name: index for index, name in enumerate(class_names)}
print(f"Classes: {len(class_names)}")
print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))

def build_split(split, shuffle=False):
    datasets = []

    for root in roots:
        local_classes = sorted(
            p.name for p in (root / split).iterdir() if p.is_dir()
        )
        if local_classes != classes_by_root[root]:
            raise SystemExit(f"Class folders differ between splits in {root}")

        dataset = tf.keras.utils.image_dataset_from_directory(
            root / split,
            class_names=local_classes,
            label_mode="int",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=42,
        )

        label_lookup = tf.constant(
            [class_to_index[name] for name in local_classes],
            dtype=tf.int32,
        )

        def remap(images, labels, lookup=label_lookup):
            images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
            return images, tf.gather(lookup, labels)

        datasets.append(
            dataset.map(remap, num_parallel_calls=autotune)
        )

    if shuffle:
        # FIXED: mix all three datasets photo by photo (each one already shuffled
        # file by file above) instead of reading them one after another.
        sizes = [max(int(d.cardinality()), 1) for d in datasets]
        combined = tf.data.Dataset.sample_from_datasets(
            [d.unbatch() for d in datasets],
            weights=[s / sum(sizes) for s in sizes],
            seed=42,
        ).batch(batch_size)
    else:
        combined = datasets[0]
        for dataset in datasets[1:]:
            combined = combined.concatenate(dataset)

    return combined.prefetch(autotune)

train_data = build_split("train", shuffle=True)
valid_data = build_split("valid")
test_data = build_split("test")

train_samples = sum(
    1 for root in roots
    for class_name in classes_by_root[root]
    for path in (root / "train" / class_name).rglob("*")
    if path.is_file() and path.suffix.lower() in image_extensions
)

steps_per_epoch = (train_samples + batch_size - 1) // batch_size

print("Training images:", train_samples)
print("Steps per epoch:", steps_per_epoch)

train_data = train_data.repeat()

train_counts = Counter()
for root in roots:
    for class_name in classes_by_root[root]:
        folder = root / "train" / class_name
        train_counts[class_name] = sum(
            1 for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in image_extensions
        )

total_train = sum(train_counts.values())
weights = tf.constant(
    [
        total_train / (len(class_names) * train_counts[name])
        for name in class_names
    ],
    dtype=tf.float32,
)

def add_sample_weights(images, labels):
    return images, labels, tf.gather(weights, labels)

train_data = train_data.map(add_sample_weights, num_parallel_calls=autotune)

base = tf.keras.applications.MobileNetV2(
    input_shape=(*image_size, 3),
    include_top=False,
    weights="imagenet",
)
base.trainable = False

inputs = tf.keras.Input(shape=(*image_size, 3))
x = tf.keras.layers.RandomFlip("horizontal")(inputs)
x = tf.keras.layers.RandomRotation(0.05)(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.25)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

output_dir = project / "models"
output_dir.mkdir(parents=True, exist_ok=True)
model_path = output_dir / "urban_agri_care.keras"

with (output_dir / "class_names.json").open("w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=2)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        model_path,
        monitor="val_loss",
        save_best_only=True,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    ),
]


# Train the model and capture training history
history = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=epochs,
    steps_per_epoch=steps_per_epoch,
    callbacks=callbacks,
)

# Save training history
history_path = output_dir / "training_history.json"

with open(history_path, "w", encoding="utf-8") as file:
    json.dump(history.history, file, indent=4)

print(f"Training history saved to: {history_path}")

# Evaluate the model
print("\nTest evaluation:")
test_loss, test_accuracy = model.evaluate(test_data)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

# Save the best model weights restored by EarlyStopping
model.save(model_path)

print(f"Model saved to: {model_path}")
print(f"Class labels saved to: {output_dir / 'class_names.json'}")