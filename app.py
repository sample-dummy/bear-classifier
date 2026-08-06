import streamlit as st
import torch
from torchvision import transforms
from PIL import Image

st.set_page_config(page_title="Bear Classifier")

CLASSES = ["black", "grizzly", "teddy"]

device = "cpu"

model = torch.jit.load("bear_classifier.pt", map_location=device)
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

st.title("🐻 Bear Classifier")

uploaded = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    img = Image.open(uploaded).convert("RGB")

    st.image(img)

    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    idx = probs.argmax().item()

    st.success(f"Prediction: {CLASSES[idx]}")
    st.write(f"Confidence: {probs[idx]:.2%}")

    st.subheader("Probabilities")

    for cls, p in zip(CLASSES, probs):
        st.write(f"{cls}: {p:.2%}")