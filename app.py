import streamlit as st
from transformers import pipeline
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="AI Image Recognition",
    page_icon="🖼️",
    layout="centered"
)

# Application title
st.title("🖼️ AI Image Recognition")
st.write("Upload an image and let AI identify the objects in it!")

# Load AI model
@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="google/vit-base-patch16-224"
    )

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")

    # Display image
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Recognition button
    if st.button("Recognize Image"):

        with st.spinner("AI is analyzing your image..."):

            try:
                classifier = load_model()

                # Predict image
                results = classifier(image)

                st.success("Image Recognition Completed!")

                st.subheader("Prediction Results")

                # Display predictions
                for result in results[:5]:
                    label = result["label"]
                    score = result["score"]

                    st.write(f"**{label}**")
                    st.progress(float(score))
                    st.write(f"Confidence: {score * 100:.2f}%")

            except Exception as e:
                st.error(f"Error: {e}")

else:
    st.info("Please upload an image to start recognition.")