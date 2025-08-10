import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("multiclass_fish_image_model.h5")


class_names = [
    'animal fish',
    'animal fish bass',
    'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream',
    'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet',
    'fish sea_food red_sea_bream',
    'fish sea_food sea_bass',
    'fish sea_food shrimp',
    'fish sea_food striped_red_mullet',
    'fish sea_food trout'
]


st.title("🐟 Multiclass Fish Image Classification")


uploaded_file = st.file_uploader("Upload a fish image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    
    image = image.resize((128, 128))  # Match model input size
    img_array = np.array(image) / 255.0  # Normalize to [0, 1]
    img_array = img_array.reshape((1, 128, 128, 3))  # Add batch dimension

    
    prediction = model.predict(img_array)[0]  # Single prediction
    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = prediction[predicted_index] * 100

   
    st.markdown(f"### 🐠 Prediction: **{predicted_class.upper()}**")
    st.markdown(f"**Confidence:** {confidence:.2f}%")


if st.button("Clear"):
    st.experimental_rerun()
