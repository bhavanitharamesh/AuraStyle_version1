import streamlit as st
import numpy as np
import cv2
import joblib
from PIL import Image

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="AuraStyle AI",
    page_icon="🎨",
    layout="centered"
)

st.title("🎨 AuraStyle AI")
st.write(
    "Upload your face image and discover your personalized color palette."
)

# -----------------------------
# LOAD MODELS
# -----------------------------

knn = joblib.load("models/aurastyle_knn.pkl")

season_encoder = joblib.load(
    "models/season_encoder.pkl"
)

undertone_encoder = joblib.load(
    "models/undertone_encoder.pkl"
)

# -----------------------------
# COLOR RECOMMENDATIONS
# -----------------------------

color_recommendations = {

    "Spring":[
        "Coral",
        "Peach",
        "Mint Green",
        "Cream",
        "Turquoise"
    ],

    "Summer":[
        "Lavender",
        "Powder Blue",
        "Sky Blue",
        "Rose Pink",
        "Soft Grey"
    ],

    "Autumn":[
        "Olive Green",
        "Mustard",
        "Rust",
        "Camel",
        "Chocolate Brown"
    ],

    "Winter":[
        "Emerald Green",
        "Royal Blue",
        "Pure White",
        "Ruby Red",
        "Black"
    ]

}

avoid_colors = {

    "Spring":[
        "Black",
        "Dark Grey",
        "Neon Green"
    ],

    "Summer":[
        "Orange",
        "Olive",
        "Mustard"
    ],

    "Autumn":[
        "Lavender",
        "Silver",
        "Icy Blue"
    ],

    "Winter":[
        "Peach",
        "Camel",
        "Mustard"
    ]

}

# -----------------------------
# IMAGE UPLOAD
# -----------------------------

uploaded_file = st.file_uploader(

    "Upload your face image",

    type=["jpg","jpeg","png"]

)

# -----------------------------
# IMAGE PROCESSING
# -----------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    image = np.array(image)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    # -----------------------------
    # Extract Center Skin Region
    # -----------------------------

    h, w, _ = image.shape

    face = image[
        int(h*0.30):int(h*0.70),
        int(w*0.30):int(w*0.70)
    ]

    face_rgb = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )

    avg = np.mean(
        face_rgb.reshape(-1,3),
        axis=0
    )

    R = int(avg[0])
    G = int(avg[1])
    B = int(avg[2])

    st.subheader("🎨 Detected Skin Color")

    col1, col2 = st.columns([1,2])

    with col1:

        box = np.zeros((120,120,3),dtype=np.uint8)
        box[:] = (B,G,R)

        st.image(
            cv2.cvtColor(box,cv2.COLOR_BGR2RGB),
            width=120
        )

    with col2:

        st.write(f"🔴 Red : {R}")
        st.write(f"🟢 Green : {G}")
        st.write(f"🔵 Blue : {B}")

    # -----------------------------
    # Detect Undertone
    # -----------------------------

    if R > B:
        undertone = "Warm"
    else:
        undertone = "Cool"

    st.write(f"🌡 Undertone : **{undertone}**")

    undertone_encoded = undertone_encoder.transform(
        [undertone]
    )[0]

    # -----------------------------
    # Predict Season
    # -----------------------------

    sample = [[
        R,
        G,
        B,
        undertone_encoded
    ]]

    prediction = knn.predict(sample)

    season = season_encoder.inverse_transform(
        prediction
    )[0]

    st.success(f"✨ Your Season is **{season}**")


    # -----------------------------
    # COLOR PALETTE
    # -----------------------------

    st.markdown("---")
    st.subheader("🌈 Your Recommended Color Palette")

    color_hex = {

        "Coral":"#FF7F50",
        "Peach":"#FFDAB9",
        "Mint Green":"#98FF98",
        "Cream":"#FFFDD0",
        "Turquoise":"#40E0D0",

        "Lavender":"#E6E6FA",
        "Powder Blue":"#B0E0E6",
        "Sky Blue":"#87CEEB",
        "Rose Pink":"#FF66CC",
        "Soft Grey":"#D3D3D3",

        "Olive Green":"#808000",
        "Mustard":"#FFDB58",
        "Rust":"#B7410E",
        "Camel":"#C19A6B",
        "Chocolate Brown":"#7B3F00",

        "Emerald Green":"#50C878",
        "Royal Blue":"#4169E1",
        "Pure White":"#FFFFFF",
        "Ruby Red":"#E0115F",
        "Black":"#000000"
    }

    palette = color_recommendations[season]

    cols = st.columns(len(palette))

    for i, color in enumerate(palette):

        with cols[i]:

            st.markdown(
                f"""
                <div style="
                    background-color:{color_hex[color]};
                    height:80px;
                    border-radius:10px;
                    border:1px solid #cccccc;">
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"<center><b>{color}</b></center>",
                unsafe_allow_html=True
            )

    # -----------------------------
    # COLORS TO AVOID
    # -----------------------------

    st.markdown("---")
    st.subheader("❌ Colors to Avoid")

    for item in avoid_colors[season]:
        st.warning(item)

    # -----------------------------
    # STYLING TIPS
    # -----------------------------

    st.markdown("---")
    st.subheader("👗 Styling Tips")

    tips = {

        "Spring":[
            "Wear warm pastel shades.",
            "Gold jewellery complements your complexion.",
            "Choose cream or beige outfits."
        ],

        "Summer":[
            "Soft cool colors suit you best.",
            "Silver accessories look elegant.",
            "Pastel blue and lavender are excellent choices."
        ],

        "Autumn":[
            "Earthy shades enhance your look.",
            "Brown leather accessories pair well.",
            "Olive and mustard outfits are ideal."
        ],

        "Winter":[
            "Wear bold, high-contrast colors.",
            "Black and white combinations are timeless.",
            "Emerald green and royal blue stand out beautifully."
        ]

    }

    for tip in tips[season]:
        st.success("✔ " + tip)

    # -----------------------------
    # FOOTER
    # -----------------------------

    st.markdown("---")

    st.markdown(
        """
        <center>

        <h3>🎨 AuraStyle AI</h3>

        <p>AI-Powered Personal Color Palette Recommender</p>

        <p><b>Developed by Bhavanitha Ramesh</b></p>

        </center>
        """,
        unsafe_allow_html=True
    )