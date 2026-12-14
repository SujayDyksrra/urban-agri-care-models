# NOTE (Dec 2026): the recommended script is now Codes/train.py (see README.md).
# This file is kept for reference, with its shuffling bug fixed: it used to read
# the photos class by class and shuffle only inside a 512-photo window, so each
# epoch showed one class after another and the model favoured the last classes.
from collections import Counter
from pathlib import Path
import json
import math
import tensorflow as tf

project = Path(__file__).resolve().parent.parent
roots = [
    project / "Datasets" / "Chilli_Cleaned",
    project / "Datasets" / "Rice_Cleaned_Complete",
    project / "Datasets" / "PlantVillage_Cleaned",
]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
crop_names = ["Chilli", "Pepper", "Potato", "Rice", "Tomato"]
crop_to_index = {name: index for index, name in enumerate(crop_names)}
image_size = (224, 224)
batch_size = 32
autotune = tf.data.AUTOTUNE

def crop_for(root, class_name):
    if root.name == "Chilli_Cleaned":
        return "Chilli"
    if root.name == "Rice_Cleaned_Complete":
        return "Rice"
    if class_name.startswith("Pepper__"):
        return "Pepper"
    if class_name.startswith("Potato___"):
        return "Potato"
    if class_name.startswith("Tomato_"):
        return "Tomato"
    raise ValueError(f"Can't identify crop for {root.name}/{class_name}")

classes_by_root = {}
crop_counts = Counter()

for root in roots:
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}")

    classes = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    classes_by_root[root] = classes

    for class_name in classes:
        crop = crop_for(root, class_name)
        folder = root / "train" / class_name
        crop_counts[crop] += sum(
            1 for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        )

def image_count(split):
    return sum(
        1
        for root in roots
        for class_name in classes_by_root[root]
        for path in (root / split / class_name).rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )

def build_split(split, shuffle=False):
    datasets = []

    for root in roots:
        local_classes = classes_by_root[root]
        dataset = tf.keras.utils.image_dataset_from_directory(
            root / split,
            class_names=local_classes,
            label_mode="int",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=42,
            verbose=False,
        )

        crop_lookup = tf.constant(
            [crop_to_index[crop_for(root, name)] for name in local_classes],
            dtype=tf.int32,
        )

        def map_to_crop(images, labels, lookup=crop_lookup):
            images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
            return images, tf.gather(lookup, labels)

        datasets.append(dataset.map(map_to_crop, num_parallel_calls=autotune))

    if shuffle:
        # FIXED: mix all three datasets photo by photo (each one already shuffled
        # file by file above) instead of reading them one after another.
        sizes = [max(int(d.cardinality()), 1) for d in datasets]
        combined = tf.data.Dataset.sample_from_datasets(
            [d.unbatch() for d in datasets],
            weights=[s / sum(sizes) for s in sizes],
            seed=42,
        )
    else:
        combined = datasets[0]
        for dataset in datasets[1:]:
            combined = combined.concatenate(dataset)
        combined = combined.unbatch()
    return combined.batch(batch_size).repeat().prefetch(1)

train_data = build_split("train", shuffle=True)
valid_data = build_split("valid")
test_data = build_split("test")

total_train = sum(crop_counts.values())
weights = tf.constant(
    [
        total_train / (len(crop_names) * crop_counts[name])
        for name in crop_names
    ],
    dtype=tf.float32,
)

def add_weights(images, labels):
    return images, labels, tf.gather(weights, labels)

train_data = train_data.map(add_weights, num_parallel_calls=autotune)

source_model = tf.keras.models.load_model(
    project / "models" / "urban_agri_care_finetuned.keras",
    compile=False,
)
backbone = next(
    (layer for layer in source_model.layers if isinstance(layer, tf.keras.Model)),
    None,
)
if backbone is None:
    raise SystemExit("Could not find MobileNetV2 in the saved model.")
backbone.trainable = False

inputs = tf.keras.Input(shape=(*image_size, 3))
x = tf.keras.layers.RandomFlip("horizontal")(inputs)
x = tf.keras.layers.RandomRotation(0.05)(x)
x = backbone(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.25)(x)
outputs = tf.keras.layers.Dense(len(crop_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

output_dir = project / "models"
output_dir.mkdir(parents=True, exist_ok=True)
model_path = output_dir / "crop_classifier.keras"

with (output_dir / "crop_names.json").open("w", encoding="utf-8") as file:
    json.dump(crop_names, file, indent=2)

train_steps = math.ceil(image_count("train") / batch_size)
valid_steps = math.ceil(image_count("valid") / batch_size)
test_steps = math.ceil(image_count("test") / batch_size)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        model_path, monitor="val_loss", save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    ),
]

model.fit(
    train_data,
    validation_data=valid_data,
    epochs=5,
    steps_per_epoch=train_steps,
    validation_steps=valid_steps,
    callbacks=callbacks,
    shuffle=False,
)

print("\nCrop classifier test evaluation:")
model.evaluate(test_data, steps=test_steps)
model.save(model_path)
print(f"Crop classifier saved to: {model_path}")