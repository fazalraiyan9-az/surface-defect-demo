import streamlit as st
from PIL import Image

import inference as inf

st.set_page_config(page_title="Surface defect segmentation", layout="centered")


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return inf.load_models()


st.title("Industrial surface defect segmentation")
st.write("Upload a grayscale surface strip (128 × 800). The app overlays the predicted defect masks. "
         "Model: DeepLabV3+ (ResNet34) + U-Net (EfficientNet-B0) blend with flip test-time augmentation.")
st.markdown("🔴 defect_a · 🟢 defect_b · 🔵 defect_c · 🟠 defect_d")

with st.sidebar:
    st.header("Settings")
    tau = st.slider("Threshold τ", 0.10, 0.90, inf.TAU, 0.05)
    min_area = st.slider("Minimum blob size (pixels)", 0, 300, inf.MIN_AREA, 10)
    st.caption("Defaults are the values tuned on the validation set (τ = 0.35, 100 px).")

upload = st.file_uploader("Upload a surface strip", type=["png", "jpg", "jpeg"])

if upload is not None:
    gray = inf.prepare(Image.open(upload))
    key = (upload.name, upload.size)
    if st.session_state.get("key") != key:             # run the models only for a new image
        with st.spinner("Running both models with flip augmentation..."):
            st.session_state["probs"] = inf.predict_probs(get_models(), gray)
        st.session_state["key"] = key

    overlay, found = inf.make_overlay(gray, st.session_state["probs"], tau, min_area)
    st.subheader("Input")
    st.image(gray, use_container_width=True)
    st.subheader("Predicted masks")
    st.image(overlay, use_container_width=True)

    detected = [name for name, pixels in found.items() if pixels > 0]
    if detected:
        st.success("Defects found: " + ", ".join(detected))
    else:
        st.info("No defects predicted.")
    with st.expander("Predicted pixels per class"):
        st.write(found)
