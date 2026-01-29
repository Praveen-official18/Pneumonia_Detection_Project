import os
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# ----------------------------
# SETTINGS
# ----------------------------
dataset_dir = "dataset"
img_size = (224, 224)
batch_size = 32
epochs = 15
num_classes = 2

# ----------------------------
# STEP 1: FORCE RGB INPUT
# ----------------------------
def force_rgb(folder_path):
    for file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file)
        img = Image.open(img_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
            img.save(img_path)

folders = [
    'train/NORMAL','train/PNEUMONIA',
    'val/NORMAL','val/PNEUMONIA',
    'test/NORMAL','test/PNEUMONIA'
]

print("Checking all images for RGB...")
for folder in folders:
    force_rgb(os.path.join(dataset_dir, folder))
print("All images are RGB ✅")

# ----------------------------
# STEP 2: DATA AUGMENTATION
# ----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(dataset_dir, "train"),
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    color_mode='rgb'
)

val_generator = val_datagen.flow_from_directory(
    os.path.join(dataset_dir, "val"),
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    color_mode='rgb'
)

test_generator = test_datagen.flow_from_directory(
    os.path.join(dataset_dir, "test"),
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False,
    color_mode='rgb'
)

# ----------------------------
# STEP 3: BUILD MODEL
# ----------------------------
base_model = EfficientNetB0(
    weights=None,   # ⚠️ No pretrained weights
    include_top=False,
    input_shape=(224,224,3)  # Force RGB
)
base_model.trainable = True  # Full training

x = GlobalAveragePooling2D()(base_model.output)
output = Dense(num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------
# STEP 4: TRAIN MODEL
# ----------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs
)

# ----------------------------
# STEP 5: SAVE MODEL
# ----------------------------
model.save("pneumonia_model.h5")
print("Model saved as pneumonia_model.h5 ✅")

# ----------------------------
# STEP 6: PLOT HISTORY
# ----------------------------
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# ----------------------------
# STEP 7: TEST EVALUATION
# ----------------------------
test_loss, test_acc = model.evaluate(test_generator)
print(f"Test Accuracy: {test_acc*100:.2f}% ✅")
