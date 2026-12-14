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
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_size = (224, 224)
batch_size = 32
autotune = tf.data.AUTOTUNE

with (project / "models" / "class_names.json").open(encoding="utf-8") as file:
    class_names = json.load(file)
class_to_index = {name: index for index, name in enumerate(class_names)}

classes_by_root = {}
for root in roots:
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}")
    classes = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    classes_by_root[root] = classes

if set(class_names) != {
    name for classes in classes_by_root.values() for name in classes
}:
    raise SystemExit("Dataset classes do not match models/class_names.json")

def image_count(split):
    return sum(
        1
        for root in roots
        for class_name in classes_by_root[root]
        for path in (root / split / class_name).rglob("*")
        if path.is_file() and path.suffix.lower() in image_extensions
    )

train_counts = Counter({
    class_name: sum(
        1
        for root in roots
        if class_name in classes_by_root[root]
        for path in (root / "train" / class_name).rglob("*")
        if path.is_file() and path.suffix.lower() in image_extensions
    )
    for class_name in class_names
})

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
        lookup = tf.constant(
            [class_to_index[name] for name in local_classes],
            dtype=tf.int32,
        )

        def remap(images, labels, label_lookup=lookup):
            images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
            return images, tf.gather(label_lookup, labels)

        datasets.append(dataset.map(remap, num_parallel_calls=autotune))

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

total_train = sum(train_counts.values())
sample_weights = tf.constant(
    [
        total_train / (len(class_names) * train_counts[name])
        for name in class_names
    ],
    dtype=tf.float32,
)

def add_sample_weights(images, labels):
    return images, labels, tf.gather(sample_weights, labels)

train_data = train_data.map(add_sample_weights, num_parallel_calls=autotune)

model = tf.keras.models.load_model(project / "models" / "urban_agri_care.keras")
backbone = next(
    (layer for layer in model.layers if isinstance(layer, tf.keras.Model)),
    None,
)
if backbone is None:
    raise SystemExit("Could not find MobileNetV2 inside the saved model.")

backbone.trainable = True
for layer in backbone.layers[:-30]:
    layer.trainable = False
for layer in backbone.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

output_dir = project / "models"
model_path = output_dir / "urban_agri_care_finetuned.keras"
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

print("\nFine tuned test evaluation:")
model.evaluate(test_data, steps=test_steps)
model.save(model_path)
print(f"Fine tuned model saved to: {model_path}")