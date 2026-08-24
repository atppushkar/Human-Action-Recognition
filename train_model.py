import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os
dataset_path = "D:\PYTHON PROGRAM MOST IMPOTANT FILE\DATA SCIENCE AI CLASSCS BY SIR\BRAINWAVE AI INDIA UDAIPUR\PROJECT FOR CV\Human Action Recognition 9\Human_Activity_Recognition\Human Action Recognition"
train_data = tf.keras.utils.image_dataset_from_directory(
 dataset_path,
 validation_split=0.2,
 subset="training",
 seed=123,
 image_size=(128, 128),
 batch_size=32
)
validation_data = tf.keras.utils.image_dataset_from_directory(
 dataset_path,
 validation_split=0.2,
 subset="validation",
 seed=123,
 image_size=(128, 128),
 batch_size=32
)
class_names = train_data.class_names
print("Classes:", class_names)
normalization_layer = layers.Rescaling(1./255)
train_data = train_data.map(lambda x, y: (normalization_layer(x), y))
validation_data = validation_data.map(lambda x, y: (normalization_layer(x), y))
model = models.Sequential([
 layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
 layers.MaxPooling2D(2,2),
 layers.Conv2D(64, (3,3), activation='relu'),
 layers.MaxPooling2D(2,2),
 layers.Conv2D(128, (3,3), activation='relu'),
 layers.MaxPooling2D(2,2),
 layers.Flatten(),
 layers.Dense(128, activation='relu'),
 layers.Dropout(0.5),
 layers.Dense(len(class_names), activation='softmax')
])
model.compile(
 optimizer='adam',
 loss='sparse_categorical_crossentropy',
 metrics=['accuracy']
)
history = model.fit(
 train_data,
 validation_data=validation_data,
 epochs=10
)
os.makedirs("saved_model", exist_ok=True)
model.save("saved_model/human_activity_model.h5")
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Human Activity Recognition Accuracy")
plt.show()