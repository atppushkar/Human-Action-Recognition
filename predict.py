import tensorflow as tf
import numpy as np
model = tf.keras.models.load_model("saved_model/human_activity_model.h5")
class_names = {
 "calling": 1,
 "clapping": 2,
 "cycling": 3,
 "dancing": 4,
 "eating": 5,
 "running": 6,
 "sitting": 7,
 "standing": 8,
 "walking": 9
}
image_path = r"D:\PYTHON PROGRAM MOST IMPOTANT FILE\DATA SCIENCE AI CLASSCS BY SIR\BRAINWAVE AI INDIA UDAIPUR\PROJECT FOR CV\Human Action Recognition\Testing_set\walking\walking_01.jpg"
img = tf.keras.utils.load_img(
 image_path,
 target_size=(128, 128)
)
img_array = tf.keras.utils.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)
prediction = model.predict(img_array)
predicted_class = class_names[np.argmax(prediction)]
confidence = np.max(prediction) * 100
print("Predicted Activity:", predicted_class)
print("Confidence:", confidence)