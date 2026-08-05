import streamlit as st
from fastai.vision.all import *

st.set_page_config(page_title="Bear Classifier")

st.title("Bear Classifier")

st.write("Upload an image of a bear.")

import pathlib
import platform

if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath

learn = load_learner("bear_classifier.pkl")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = PILImage.create(uploaded_file)

    st.image(img, caption="Uploaded Image")

    pred, pred_idx, probs = learn.predict(img)

    st.success(f"Prediction: {pred}")

    st.write(f"Confidence: {probs[pred_idx]:.2%}")