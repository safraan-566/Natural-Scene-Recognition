
import os
import streamlit as st
import cv2
import numpy as np
import joblib

from PIL import Image
from skimage.feature import hog


# ==================================================
# 1. PAGE SETTINGS
# ==================================================

st.set_page_config(
    page_title="Natural Scene Recognition",
    page_icon="🌍",
    layout="wide"
)


# ==================================================
# 2. PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "best_model.pkl"
)

ENCODER_PATH = os.path.join(
    BASE_DIR, "model", "label_encoder.pkl"
)


# ==================================================
# 3. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    return model, label_encoder


try:
    model, label_encoder = load_model()

except Exception as e:
    st.error("Unable to load the trained model.")
    st.write("Check these model files:")
    st.code(
        "model/best_model.pkl\n"
        "model/label_encoder.pkl"
    )
    st.exception(e)
    st.stop()


# ==================================================
# 4. SCENE CATEGORIES
# ==================================================

categories = {
    "buildings": "🏢",
    "forest": "🌲",
    "glacier": "🧊",
    "mountain": "⛰️",
    "sea": "🌊",
    "street": "🛣️"
}


# ==================================================
# 5. CUSTOM CSS DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #080D1B,
        #11182C
    );
    color: #FFFFFF;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #C4B5FD !important;
}

p {
    color: #CBD5E1;
}

.hero {
    background: linear-gradient(
        120deg,
        #242D66,
        #51258F
    );
    padding: 45px 25px;
    border-radius: 22px;
    text-align: center;
    margin-bottom: 30px;
    border: 1px solid #6251B5;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 42px;
    margin-bottom: 15px;
}

.hero p {
    color: #E9E5FF !important;
    font-size: 17px;
    line-height: 1.7;
}

.welcome-card {
    background: #172238;
    border: 1px solid #334155;
    padding: 25px;
    border-radius: 18px;
    margin: 20px 0;
}

.welcome-card h3 {
    color: #C4B5FD !important;
}

.welcome-card p {
    color: #CBD5E1 !important;
    font-size: 16px;
    line-height: 1.7;
}

.info-card {
    background: #172238;
    border: 1px solid #334155;
    padding: 24px;
    border-radius: 18px;
    min-height: 170px;
    text-align: center;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #C4B5FD !important;
    font-size: 21px;
}

.info-card p {
    color: #CBD5E1 !important;
    font-size: 16px;
    line-height: 1.6;
}

.scene-card {
    background: #172238;
    border: 1px solid #334155;
    padding: 18px 8px;
    border-radius: 16px;
    text-align: center;
    min-height: 115px;
}

.scene-card h3 {
    color: #C4B5FD !important;
    font-size: 24px;
}

.scene-card p {
    color: #FFFFFF !important;
    font-size: 15px;
}

.result-card {
    background: linear-gradient(
        120deg,
        #222A60,
        #49277F
    );
    border: 1px solid #8B5CF6;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}

.result-card h2 {
    color: #FFFFFF !important;
    font-size: 30px;
}

.result-card p {
    color: #E9E5FF !important;
    font-size: 17px;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #6D4AFF,
        #9333EA
    );
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-size: 17px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #805EFF,
        #A855F7
    );
    border: 1px solid #C4B5FD;
}

[data-testid="stFileUploader"] {
    background: #172238;
    border: 1px dashed #A78BFA;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: #172238 !important;
}

[data-testid="stFileUploader"] section button {
    background: #5145CD !important;
    color: white !important;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #FFFFFF !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #FFFFFF !important;
}

hr {
    border-color: #475569;
    margin-top: 35px;
    margin-bottom: 35px;
}

.footer {
    text-align: center;
    color: #A5B4FC;
    padding: 25px;
    margin-top: 35px;
}

.footer h3 {
    color: #C4B5FD !important;
}

.footer p {
    color: #CBD5E1 !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 6. MAIN HEADING AND SUBTITLE
# ==================================================

st.html("""
<div class="hero">

    <h1>🌍 Natural Scene Recognition</h1>

    <p>
        Using Machine Learning and Computer Vision
    </p>

    <p>
        Upload an image and discover its scene category
        with Artificial Intelligence.
    </p>

</div>
""")


# ==================================================
# 7. WELCOME SECTION
# ==================================================

st.html("""
<div class="welcome-card">

    <h3>✨ Welcome to Natural Scene Recognition</h3>

    <p>
        Natural Scene Recognition is a Machine Learning
        application that identifies different natural scenes
        from uploaded images.
    </p>

    <p>
        Our trained model analyzes image features and predicts
        one of six scene categories.
    </p>

</div>
""")


# ==================================================
# 8. SUPPORTED SCENE CATEGORIES
# ==================================================

st.markdown("## 🏞️ Supported Scene Categories")

scene_columns = st.columns(6)

for column, (scene, emoji) in zip(
    scene_columns,
    categories.items()
):

    with column:

        st.html(f"""
        <div class="scene-card">

            <h3>{emoji}</h3>

            <p>{scene.capitalize()}</p>

        </div>
        """)


# ==================================================
# 9. IMAGE UPLOAD SECTION
# ==================================================

st.markdown("## 📤 Upload Your Image")

uploaded_file = st.file_uploader(
    "Choose a scene image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG or PNG image."
)


# ==================================================
# 10. IMAGE FEATURE EXTRACTION
# ==================================================

def extract_features(image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Convert image into NumPy array
    image_array = np.array(image)

    # Convert RGB to BGR
    image_array = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    # Resize image to 64 x 64
    image_array = cv2.resize(
        image_array,
        (64, 64)
    )

    # Convert to grayscale
    gray_image = cv2.cvtColor(
        image_array,
        cv2.COLOR_BGR2GRAY
    )

    # Normalize pixel values
    gray_image = gray_image.astype(
        "float32"
    ) / 255.0

    # Extract HOG features
    features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


# ==================================================
# 11. IMAGE PREVIEW AND PREDICTION
# ==================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("---")

    st.markdown("## 🖼️ Uploaded Image")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Your Uploaded Scene Image",
            use_container_width=True
        )

    with col2:

        st.html("""
        <div class="welcome-card">

            <h3>🔍 Image Details</h3>

            <p>Image successfully uploaded.</p>

            <p>Ready for scene classification.</p>

            <p>Feature extraction: HOG</p>

            <p>Image size for model: 64 × 64</p>

        </div>
        """)

    st.markdown("### 🚀 Predict Scene Category")

    if st.button("🔮 Analyze Image"):

        try:

            with st.spinner("Analyzing your image..."):

                # Extract features
                features = extract_features(image)

                # Predict scene
                prediction = model.predict(features)

                # Convert prediction to scene name
                predicted_scene = label_encoder.inverse_transform(
                    prediction
                )[0]

                # Get prediction probabilities
                probabilities = model.predict_proba(
                    features
                )[0]

                # Calculate estimated confidence
                confidence = float(
                    np.max(probabilities)
                ) * 100

            emoji = categories.get(
                predicted_scene.lower(),
                "🌍"
            )

            st.html(f"""
            <div class="result-card">

                <h2>🎉 Prediction Completed!</h2>

                <h2>
                    {emoji} {predicted_scene.capitalize()}
                </h2>

                <p>
                    Model-estimated confidence:
                    {confidence:.2f}%
                </p>

            </div>
            """)

            # Probability section
            st.markdown("## 📊 Prediction Probability")

            for scene, probability in zip(
                label_encoder.classes_,
                probabilities
            ):

                scene_emoji = categories.get(
                    scene.lower(),
                    "🌍"
                )

                st.write(
                    f"{scene_emoji} {scene.capitalize()}: "
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

            st.info(
                "Note: Confidence represents the model's estimated "
                "probability. It does not guarantee that the "
                "prediction is correct."
            )

        except Exception as e:

            st.error("Something went wrong during prediction.")

            st.exception(e)


# ==================================================
# 12. ABOUT THIS PROJECT
# ==================================================

st.markdown("---")

st.markdown("## 💡 About This Project")

about_col1, about_col2, about_col3 = st.columns(3)


with about_col1:

    st.html("""
    <div class="info-card">

        <h3>🧠 Algorithm</h3>

        <p>Gaussian Naive Bayes</p>

    </div>
    """)


with about_col2:

    st.html("""
    <div class="info-card">

        <h3>🔍 Features</h3>

        <p>HOG Feature Extraction</p>

    </div>
    """)


with about_col3:

    st.html("""
    <div class="info-card">

        <h3>📁 Dataset</h3>

        <p>Intel Image Classification</p>

    </div>
    """)


# ==================================================
# 13. PROJECT INFORMATION
# ==================================================

st.html("""
<div class="info-card">

    <h3>🌍 Natural Scene Recognition</h3>

    <p>
        Using Machine Learning and Computer Vision
    </p>

    <p>
        This project uses image preprocessing, HOG feature
        extraction and Gaussian Naive Bayes classification
        to recognize six different scene categories.
    </p>

</div>
""")


# ==================================================
# 14. FOOTER
# ==================================================

st.html("""
<div class="footer">

    <hr>

    <h3>🌍 Natural Scene Recognition</h3>

    <p>Using Machine Learning and Computer Vision</p>

    <p>Built with Python and Streamlit</p>

    <p>© 2026 | All Rights Reserved</p>

</div>
""")
