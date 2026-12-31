
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import hashlib

from PIL import Image

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Fruit Type Classification",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# PREMIUM RESPONSIVE UI CSS
# ==========================================

st.markdown("""
<style>

#MainMenu, footer, header {
    visibility: hidden;
}

.stApp {
    background: #f6f8f5;
    color: #17251d;
}

/* MAIN CONTAINER */

.block-container {
    max-width: 1100px;
    width: 100%;
    padding: 2rem 2rem 3rem 2rem;
    margin: auto;
}

/* HEADER */

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 750;
    letter-spacing: -1.5px;
    color: #173d2b;
    margin-bottom: 8px;
}

.sub-title {
    text-align: center;
    color: #778579;
    font-size: 15px;
    margin-bottom: 35px;
}

/* CARDS */

.upload-card {
    background: white;
    border: 1px solid #e4ebe4;
    border-radius: 24px;
    padding: 25px;
    box-shadow: 0 8px 30px rgba(28, 56, 36, 0.04);
}

.result-card {
    background: white;
    border: 1px solid #e4ebe4;
    border-radius: 24px;
    padding: 30px;
    box-shadow: 0 8px 30px rgba(28, 56, 36, 0.04);
    text-align: center;
}

/* RESULT TEXT */

.result-fruit {
    font-size: 38px;
    font-weight: 750;
    color: #173d2b;
    margin-top: 10px;
}

.result-status {
    display: inline-block;
    padding: 8px 20px;
    border-radius: 30px;
    font-size: 14px;
    font-weight: 650;
    margin-top: 12px;
}

.fresh-status {
    background: #e5f6e9;
    color: #218344;
}

.rotten-status {
    background: #fff0e8;
    color: #c65331;
}

.confidence-label {
    color: #829084;
    font-size: 13px;
    margin-top: 28px;
}

.confidence-value {
    color: #173d2b;
    font-size: 32px;
    font-weight: 750;
    margin-top: 4px;
}

/* BUTTON */

div.stButton > button {
    background: #194b32;
    color: white;
    border: none;
    border-radius: 14px;
    height: 52px;
    font-size: 16px;
    font-weight: 650;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: #246440;
    color: white;
    border: none;
}

/* UPLOADER */

[data-testid="stFileUploader"] {
    background: #f8faf7;
    border: 1px dashed #b8cbbb;
    border-radius: 16px;
    padding: 16px;
    width: 100%;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

/* IMAGE RESPONSIVENESS */

[data-testid="stImage"] img {
    width: 100%;
    height: auto;
    max-height: 550px;
    object-fit: contain;
    border-radius: 12px;
}

/* PROGRESS */

[data-testid="stProgress"] {
    width: 100%;
}

/* TABLET */

@media screen and (max-width: 992px) {

    .block-container {
        max-width: 95%;
        padding: 1.8rem 1.2rem 2.5rem 1.2rem;
    }

    .main-title {
        font-size: 34px;
    }

    .upload-card,
    .result-card {
        padding: 22px;
    }

    .result-fruit {
        font-size: 34px;
    }

}

/* MOBILE */

@media screen and (max-width: 768px) {

    .block-container {
        max-width: 100%;
        padding: 1.2rem 1rem 2rem 1rem;
    }

    /* Stack columns vertically */

    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 1.5rem !important;
    }

    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }

    .main-title {
        font-size: 29px;
        letter-spacing: -0.8px;
        line-height: 1.2;
    }

    .sub-title {
        font-size: 13px;
        padding: 0 8px;
        margin-bottom: 25px;
    }

    .upload-card {
        padding: 18px;
        border-radius: 20px;
    }

    .result-card {
        padding: 22px 16px;
        border-radius: 20px;
    }

    .result-fruit {
        font-size: 32px;
    }

    .confidence-value {
        font-size: 28px;
    }

    .confidence-label {
        margin-top: 22px;
    }

    [data-testid="stImage"] img {
        max-height: 450px;
    }

    div.stButton > button {
        height: 50px;
        font-size: 15px;
    }

    [data-testid="stFileUploader"] {
        padding: 10px;
    }

}

/* SMALL MOBILE */

@media screen and (max-width: 480px) {

    .block-container {
        padding: 1rem 0.8rem 1.5rem 0.8rem;
    }

    .main-title {
        font-size: 25px;
    }

    .sub-title {
        font-size: 12px;
    }

    .upload-card {
        padding: 15px;
    }

    .result-card {
        padding: 20px 12px;
    }

    .result-fruit {
        font-size: 29px;
    }

    .result-status {
        font-size: 13px;
        padding: 7px 17px;
    }

    .confidence-value {
        font-size: 26px;
    }

    [data-testid="stImage"] img {
        max-height: 380px;
    }

}

/* FOOTER */

hr {
    border-color: #e6ece5;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "model/fruit_detector_v2.keras"
    )

    with open("model/class_names.json", "r") as f:
        class_names = json.load(f)

    return model, class_names


model, class_names = load_model()

# ==========================================
# SESSION STATE
# ==========================================

if "result" not in st.session_state:
    st.session_state.result = None

if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Fruit Fresh Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Upload a fruit image to identify its type and condition.'
    '</div>',
    unsafe_allow_html=True
)

# ==========================================
# MAIN LAYOUT
# ==========================================

left, right = st.columns(
    [1, 1],
    gap="large"
)

# ==========================================
# IMAGE UPLOAD
# ==========================================

with left:

    st.markdown(
        '<div class="upload-card">',
        unsafe_allow_html=True
    )

    st.subheader("Upload Image")

    uploaded_file = st.file_uploader(
        "Choose a fruit image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
        key="fruit_upload"
    )

    image = None

    if uploaded_file:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.md5(
            image_bytes
        ).hexdigest()

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        # Reset result for every new image

        if st.session_state.last_uploaded_file != image_hash:

            st.session_state.result = None

            st.session_state.last_uploaded_file = image_hash

        st.image(
            image,
            use_container_width=True
        )

    else:

        st.session_state.result = None
        st.session_state.last_uploaded_file = None

        st.markdown(
            """
            <div style="
                text-align:center;
                padding:35px 10px;
                color:#829084;
            ">
                <div style="font-size:55px;">🍎</div>
                <div style="font-size:15px;">
                    Upload an image of an apple, banana or orange
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    detect_button = st.button(
        "Detect Fruit",
        use_container_width=True,
        disabled=(image is None)
    )

# ==========================================
# PREDICTION
# ==========================================

if detect_button and image is not None:

    with st.spinner("Analyzing image..."):

        img = image.resize(
            (160, 160)
        )

        img_array = np.array(
            img,
            dtype=np.float32
        )

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        prediction = model.predict(
            img_array,
            verbose=0
        )

        predicted_index = np.argmax(
            prediction[0]
        )

        predicted_class = class_names[
            predicted_index
        ]

        confidence = float(
            prediction[0][predicted_index] * 100
        )

        condition, fruit = predicted_class.split("_")

        fruit = fruit.title()
        condition = condition.title()

        st.session_state.result = {
            "fruit": fruit,
            "condition": condition,
            "confidence": confidence
        }

# ==========================================
# CLASSIFICATION RESULT
# ==========================================

with right:

    result = st.session_state.result

    if result is None:

        st.markdown(
            """
            <div class="result-card">

                <h3>Classification Result</h3>

                <div style="
                    padding:65px 10px;
                    color:#9aa69b;
                    text-align:center;
                ">
                    <div style="font-size:60px;">🌿</div>

                    <div style="font-size:16px; margin-top:15px;">
                        Your result will appear here
                    </div>
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        fruit = result["fruit"]
        condition = result["condition"]
        confidence = result["confidence"]

        fruit_emojis = {
            "Apple": "🍎",
            "Banana": "🍌",
            "Orange": "🍊"
        }

        fruit_emoji = fruit_emojis.get(
            fruit,
            "🍏"
        )

        status_class = (
            "fresh-status"
            if condition == "Fresh"
            else "rotten-status"
        )

        result_html = f"""
<div class="result-card">
<h3>Classification Result</h3>
<div style="padding:25px 10px 15px;">
<div style="font-size:85px;">{fruit_emoji}</div>
<div class="result-fruit">{fruit}</div>
<div class="result-status {status_class}">{condition}</div>
<div class="confidence-label">Prediction Confidence</div>
<div class="confidence-value">{confidence:.2f}%</div>
</div>
</div>
"""

        st.markdown(
            result_html,
            unsafe_allow_html=True
        )

        st.progress(
            confidence / 100
        )

        st.caption(
            "Confidence indicates the model's prediction probability."
        )

# ==========================================
# FOOTER
# ==========================================

st.markdown(
    """
    <div style="
        text-align:center;
        color:#a0aaa1;
        font-size:12px;
        margin-top:45px;
    ">
        Developed by Jaspreet Singh
    </div>
    """,
    unsafe_allow_html=True
)
