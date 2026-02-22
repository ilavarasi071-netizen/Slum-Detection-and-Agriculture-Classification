# ---------- Step 1: Install libraries ----------
!pip -q install tensorflow tensorflow-datasets matplotlib scikit-learn

import tensorflow as tf, tensorflow_datasets as tfds
import numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# ---------- Step 2: Load the EuroSAT dataset ----------
# This dataset has Sentinel-2 images of land use, including agriculture
(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "eurosat/rgb",
    split=["train[:80%]","train[80%:90%]","train[90%:]"],
    shuffle_files=True, as_supervised=True, with_info=True
)

# Agriculture-related classes in EuroSAT:
# 0 = AnnualCrop, 6 = PermanentCrop, 7 = Pasture
agri_classes = [0, 6, 7]
label_names = ds_info.features['label'].names

# Re-label into just 2 classes: Agriculture (1) and Non-Agriculture (0)
def relabel(img, label):
    y = tf.cast(tf.reduce_any(tf.equal(label, agri_classes)), tf.int32)
    return tf.image.resize(img, (128,128))/255.0, y

AUTOTUNE = tf.data.AUTOTUNE
train = ds_train.map(relabel).shuffle(2048).batch(64).prefetch(AUTOTUNE)
val   = ds_val.map(relabel).batch(64).prefetch(AUTOTUNE)
test  = ds_test.map(relabel).batch(64).prefetch(AUTOTUNE)

# ---------- Step 3: Build a simple model ----------
base = tf.keras.applications.MobileNetV2(input_shape=(128,128,3),
                                         include_top=False,
                                         weights='imagenet')
base.trainable = False
model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# ---------- Step 4: Train the model ----------
hist = model.fit(train, validation_data=val, epochs=3)  # keep it short

# ---------- Step 5: Evaluate ----------
y_true, y_pred = [], []
for X, y in test:
    p = (model.predict(X, verbose=0).ravel()>0.5).astype(int)
    y_pred += p.tolist()
    y_true += y.numpy().tolist()

print("Classification Report:\n", classification_report(y_true, y_pred,
      target_names=['Non-Agri','Agri']))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

# ---------- Step 6: Show some sample predictions ----------
import random
batch = next(iter(test))
imgs, labels = batch
probs = model.predict(imgs, verbose=0).ravel()

fig=plt.figure(figsize=(10,10))
for i in range(9):
    ax=plt.subplot(3,3,i+1)
    ax.imshow(imgs[i])
    ax.set_title(f"pred={'Agri' if probs[i]>0.5 else 'Non-Agri'} ({probs[i]:.2f})")
    ax.axis('off')
plt.show()
