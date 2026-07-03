import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="VisionInspect AI",
    layout="centered"
)

MODEL_PATH = "saved_models/ResNet50.keras"

CLASS_NAMES = [
    "casting",
    "forging",
    "defect",
    "good"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.title("VisionInspect AI")

st.write("Upload an industrial product image for quality inspection.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    img = image.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)

    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.subheader("Prediction")

    st.success(predicted_class.title())

    st.write(f"Confidence: {confidence:.2f}%")

    st.subheader("Class Probabilities")

    for cls, prob in zip(CLASS_NAMES, prediction[0]):
        st.write(f"{cls}: {prob*100:.2f}%")