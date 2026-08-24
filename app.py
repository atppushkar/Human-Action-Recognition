import streamlit as st
import tensorflow as tf

import numpy as np
from PIL import Image
st.title("Human Activity Recognition from Image")
model = tf.keras.models.load_model("saved_model/human_activity_model.h5")
class_names = [
 "calling",
 "clapping",
 "cycling",
 "dancing",
 "eating",
 "running",
 "sitting",
 "standing",
 "walking"
]
uploaded_file = st.file_uploader("Upload Human Activity Image", type=["jpg", "jpeg","png"])
if uploaded_file is not None:
 image = Image.open(uploaded_file)
 st.image(image, caption="Uploaded Image")
 image = image.resize((128, 128))
 image_array = np.array(image) / 255.0
 image_array = np.expand_dims(image_array, axis=0)
 prediction = model.predict(image_array)
 predicted_class = class_names[np.argmax(prediction)]
 confidence = np.max(prediction) * 100
 st.subheader("Prediction Result")
 st.write("Activity:", predicted_class)
 st.write("Confidence:", confidence)