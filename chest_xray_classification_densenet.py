import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import seaborn as sns
import cv2

# =========================
# CONFIG
# =========================
DATA_DIR = r"C:\Users\MOH\Desktop\univ m1\semester 2\Classification de pneumonies sur radiographies thoraciques par Transfer Learning\dataset_300"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

CLASS_NAMES = ["Normal", "COVID", "Pneumonia"]

# =========================
# LOAD DATA
# =========================
filepaths = []
labels = []

for label in CLASS_NAMES:
    class_dir = os.path.join(DATA_DIR, label)

    if not os.path.exists(class_dir):
        print("Missing folder:", class_dir)
        continue

    for file in os.listdir(class_dir):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            filepaths.append(os.path.join(class_dir, file))
            labels.append(label)

df = pd.DataFrame({"filepath": filepaths, "label": labels})

print(df["label"].value_counts())

# =========================
# STRATIFIED SPLIT
# =========================
train_df, temp_df = train_test_split(
    df, test_size=0.30, stratify=df["label"], random_state=SEED
)

val_df, test_df = train_test_split(
    temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
)

# =========================
# DATA AUGMENTATION
# =========================
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)

val_test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_gen.flow_from_dataframe(
    train_df,
    x_col="filepath",
    y_col="label",
    target_size=IMG_SIZE,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    seed=SEED,
    classes=CLASS_NAMES
)

val_data = val_test_gen.flow_from_dataframe(
    val_df,
    x_col="filepath",
    y_col="label",
    target_size=IMG_SIZE,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False,
    classes=CLASS_NAMES
)

test_data = val_test_gen.flow_from_dataframe(
    test_df,
    x_col="filepath",
    y_col="label",
    target_size=IMG_SIZE,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False,
    classes=CLASS_NAMES
)

# =========================
# MODEL
# =========================
def build_model(trainable_layers=None):

    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(224,224,3)
    )

    # freeze all
    for layer in base_model.layers:
        layer.trainable = False

    # partial unfreeze
    if trainable_layers is not None:
        for layer in base_model.layers[-trainable_layers:]:
            layer.trainable = True

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(3, activation="softmax")(x)

    return Model(base_model.input, outputs)

# =========================
# TRAIN FUNCTION
# =========================
def train_model(name, trainable_layers, lr):

    print("\nTraining:", name)

    model = build_model(trainable_layers)

    model.compile(
        optimizer=Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS
    )

    return model, history

# =========================
# STRATEGIES
# =========================

model_A, hist_A = train_model("A - Feature Extractor", None, 1e-3)
model_B, hist_B = train_model("B - Partial FT (30 layers)", 30, 1e-4)

# FULL FT
model_C = build_model(None)
for layer in model_C.layers:
    layer.trainable = True

model_C.compile(
    optimizer=Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

hist_C = model_C.fit(train_data, validation_data=val_data, epochs=EPOCHS)

# =========================
# EVALUATION (FIXED AUC)
# =========================
def evaluate(model, name):

    print("\nEvaluating:", name)

    preds = model.predict(test_data)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_data.classes

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # FIXED AUC (one-hot safe)
    y_true_onehot = tf.keras.utils.to_categorical(y_true, 3)
    auc = roc_auc_score(y_true_onehot, preds, multi_class="ovr")

    print("AUC:", auc)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES)
    plt.title(name)
    plt.show()

    return auc

auc_A = evaluate(model_A, "A")
auc_B = evaluate(model_B, "B")
auc_C = evaluate(model_C, "C")

best_model = max(
    [(auc_A, model_A), (auc_B, model_B), (auc_C, model_C)],
    key=lambda x: x[0]
)[1]

# =========================
# HISTORY PLOT
# =========================
def plot_history(hist, title):
    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.plot(hist.history["loss"])
    plt.plot(hist.history["val_loss"])
    plt.title(title + " Loss")

    plt.subplot(1,2,2)
    plt.plot(hist.history["accuracy"])
    plt.plot(hist.history["val_accuracy"])
    plt.title(title + " Accuracy")

    plt.show()

plot_history(hist_A, "A")
plot_history(hist_B, "B")
plot_history(hist_C, "C")

# =========================
# GRAD-CAM (FIXED)
# =========================
def gradcam(model, img_array, layer_name=None):

    if layer_name is None:
        layer_name = [l.name for l in model.layers if "conv" in l.name][-1]

    grad_model = Model(
        [model.inputs],
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv, preds = grad_model(img_array)
        class_idx = tf.argmax(preds[0])
        loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv)
    pooled = tf.reduce_mean(grads, axis=(0,1,2))

    conv = conv[0]
    heatmap = conv @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap + 1e-8)

    return heatmap.numpy()