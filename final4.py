import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# --- STEP 1: Environment Setup ---
base_dir = "data"
for sub in ["train/defective", "train/ok", "val/defective", "val/ok"]:
    os.makedirs(os.path.join(base_dir, sub), exist_ok=True)

# --- STEP 2: Data Augmentation (The "Link" for better accuracy) ---
# We add rotation and flips so the model learns the defect, not the orientation
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

# Check if folders are empty before proceeding
try:
    train_gen = train_datagen.flow_from_directory(
        "data/train", target_size=(224, 224), batch_size=32, class_mode='binary'
    )
    val_gen = val_datagen.flow_from_directory(
        "data/val", target_size=(224, 224), batch_size=32, class_mode='binary'
    )
except Exception as e:
    print(f"⚠️ Error: Ensure you put images in the 'data' folders first! \n{e}")
    exit()

# --- STEP 3: Model Architecture ---
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False 

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation='relu')(x)
output = Dense(1, activation='sigmoid')(x)
model = Model(inputs=base_model.input, outputs=output)

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- STEP 4: Training ---
print("🚀 Starting Training...")
model.fit(train_gen, validation_data=val_gen, epochs=5)

# --- STEP 5: Deployment Ready ---
model.save("defect_detector_v1.h5")
print("✅ Model saved as defect_detector_v1.h5")