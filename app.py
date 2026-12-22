from pose_coach import ANGLE_NAMES, POSE_NAMES
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import os
from PIL import Image

st.set_page_config(
    page_title="Yoga Pose Estimation & Feedback",
    page_icon="🧘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #64748B;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }
    .feedback-box-good {
        background-color: #ECFDF5;
        border-left: 4px solid #10B981;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .feedback-box-warn {
        background-color: #FEF3C7;
        border-left: 4px solid #F59E0B;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model = tf.keras.models.load_model('yoga_pose_model.keras')
    scaler = joblib.load('yoga_pose_scaler.joblib')
    le = joblib.load('yoga_pose_label_encoder.joblib')
    ideal_angles = pd.read_csv('ideal_angles.csv', index_col='Label')
    
    ideal_image_folder = 'ideal_images'
    ideal_images = {}
    for pose_name in ideal_angles.index:
        img_p = os.path.join(ideal_image_folder, f"{pose_name}.jpg")
        if os.path.exists(img_p):
            ideal_images[pose_name] = cv2.imread(img_p)
            
    return model, scaler, le, ideal_angles, ideal_images

model, scaler, le, ideal_angles, ideal_images = load_models()

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

angle_pair_indices = [
    (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_ELBOW, mp_pose.PoseLandmark.LEFT_WRIST),
    (mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW, mp_pose.PoseLandmark.RIGHT_WRIST),
    (mp_pose.PoseLandmark.LEFT_ELBOW, mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_HIP),
    (mp_pose.PoseLandmark.RIGHT_HIP, mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW),
    (mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.LEFT_KNEE, mp_pose.PoseLandmark.LEFT_ANKLE),
    (mp_pose.PoseLandmark.RIGHT_HIP, mp_pose.PoseLandmark.RIGHT_KNEE, mp_pose.PoseLandmark.RIGHT_ANKLE),
    (mp_pose.PoseLandmark.LEFT_ELBOW, mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW),
    (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.LEFT_KNEE),
    (mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_HIP, mp_pose.PoseLandmark.RIGHT_KNEE),
    (mp_pose.PoseLandmark.NOSE, mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.RIGHT_SHOULDER),
    (mp_pose.PoseLandmark.LEFT_WRIST, mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.LEFT_ANKLE),
    (mp_pose.PoseLandmark.RIGHT_WRIST, mp_pose.PoseLandmark.RIGHT_HIP, mp_pose.PoseLandmark.RIGHT_ANKLE)
]

angle_keys = [
    "left_elbow_angle", "right_elbow_angle", "left_shoulder_angle", "right_shoulder_angle",
    "left_knee_angle", "right_knee_angle", "hand_angle", "left_hip_angle",
    "right_hip_angle", "neck_angle_uk", "left_wrist_angle_bk", "right_wrist_angle_bk"
]

def calculate_angle(landmark1, landmark2, landmark3):
    x1, y1, _ = landmark1
    x2, y2, _ = landmark2
    x3, y3, _ = landmark3
    angle = np.degrees(np.arctan2(y3 - y2, x3 - x2) - np.arctan2(y1 - y2, x1 - x2))
    if angle < 0:
        angle += 360
    return angle

def extract_angles(landmarks):
    angles = []
    all_visibilities = []
    for pair in angle_pair_indices:
        avg_vis = (landmarks[pair[0].value].visibility + 
                   landmarks[pair[1].value].visibility + 
                   landmarks[pair[2].value].visibility) / 3
        all_visibilities.append(avg_vis)
        
        angle = calculate_angle(
            (landmarks[pair[0].value].x, landmarks[pair[0].value].y, landmarks[pair[0].value].z),
            (landmarks[pair[1].value].x, landmarks[pair[1].value].y, landmarks[pair[1].value].z),
            (landmarks[pair[2].value].x, landmarks[pair[2].value].y, landmarks[pair[2].value].z)
        )
        angles.append(angle)
        
    return angles, np.mean(all_visibilities)

# Sidebar
st.sidebar.title("🧘 Settings")

mode = st.sidebar.radio(
    "Image source",
    ["📁 Sample poses", "📤 Upload photo", "📸 Take a photo"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Sensitivity")
min_conf = st.sidebar.slider("Minimum model confidence (%)", 50, 95, 65, 5) / 100.0
max_variance = st.sidebar.slider("Maximum angle difference (°)", 5, 30, 18, 1)

sample_dict = {
    POSE_NAMES["ArdhaChandrasana"]: "dataset2/ArdhaChandrasana/Images/v1.jpeg",
    POSE_NAMES["BaddhaKonasana"]: "dataset2/BaddhaKonasana/Images/BK_59.jpg",
    POSE_NAMES["Downward_dog"]: "dataset2/Downward_dog/Images/downward_dog5.jpg",
    POSE_NAMES["Natarajasana"]: "dataset2/Natarajasana/Images/images (2).jpeg",
    POSE_NAMES["Triangle"]: "dataset2/Triangle/Images/triangle1.jpg",
    POSE_NAMES["UtkataKonasana"]: "dataset2/UtkataKonasana/Images/UK_25.jpeg",
    POSE_NAMES["Veerabhadrasana"]: "dataset2/Veerabhadrasana/Images/images (10).jpeg",
    POSE_NAMES["Vrukshasana"]: "dataset2/Vrukshasana/Images/images (1).jpeg"
}

input_image = None

if mode == "📁 Sample poses":
    chosen_pose = st.sidebar.selectbox("Choose a pose", list(sample_dict.keys()))
    sample_path = sample_dict[chosen_pose]
    if os.path.exists(sample_path):
        input_image = cv2.imread(sample_path)
    else:
        st.error(f"Could not find {sample_path}.")

elif mode == "📤 Upload photo":
    uploaded_file = st.sidebar.file_uploader("Upload a photo of your pose", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        input_image = cv2.imdecode(file_bytes, 1)

elif mode == "📸 Take a photo":
    camera_photo = st.camera_input("Hold your pose and take a full-body photo.")
    if camera_photo is not None:
        file_bytes = np.asarray(bytearray(camera_photo.read()), dtype=np.uint8)
        input_image = cv2.imdecode(file_bytes, 1)

# Main UI
st.markdown('<div class="main-title">🧘 YogaAI pose analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">See which pose the model recognizes and compare your joint angles with a reference photo.</div>', unsafe_allow_html=True)

if input_image is not None:
    # Pose Detection
    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.3, model_complexity=2) as pose:
        img_rgb = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
        results = pose.process(img_rgb)
        
        annotated_image = input_image.copy()
        
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                annotated_image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=4),
                mp_drawing.DrawingSpec(color=(0, 100, 255), thickness=3)
            )
            
            angles, avg_vis = extract_angles(results.pose_landmarks.landmark)
            
            if avg_vis < 0.6:
                st.warning(f"⚠️ Low landmark visibility ({avg_vis:.1%}). Make sure your whole body is in the frame.")
            else:
                # Prediction
                input_data = np.array(angles).reshape(1, -1)
                input_scaled = scaler.transform(input_data)
                pred = model.predict(input_scaled, verbose=0)
                pred_idx = np.argmax(pred)
                pred_pose = le.inverse_transform([pred_idx])[0]
                confidence = float(pred[0][pred_idx])
                
                # Visuals Side by Side
                col_left, col_right = st.columns(2)
                
                with col_left:
                    st.subheader("🎯 Your pose with landmarks")
                    st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), use_container_width=True)
                    
                with col_right:
                    st.subheader("🧘 Reference pose")
                    if pred_pose in ideal_images and ideal_images[pred_pose] is not None:
                        st.image(cv2.cvtColor(ideal_images[pred_pose], cv2.COLOR_BGR2RGB), use_container_width=True)
                    else:
                        st.info("No reference image is available for this pose.")
                
                # Metrics Row
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric(label="Detected pose", value=POSE_NAMES[pred_pose])
                with m2:
                    conf_pct = int(confidence * 100)
                    st.metric(label="Model confidence", value=f"{conf_pct}%")
                with m3:
                    if confidence >= min_conf:
                        st.metric(label="Status", value="✅ Detected")
                    else:
                        st.metric(label="Status", value="⚠️ Low confidence")
                
                st.progress(confidence if confidence <= 1.0 else 1.0)
                
                if confidence >= min_conf:
                    # Angle Differences and Feedback
                    ideal_row = ideal_angles.loc[pred_pose].values
                    diffs = input_data[0] - ideal_row
                    
                    st.markdown("---")
                    st.subheader("💡 Alignment feedback")
                    
                    feedback_items = []
                    table_rows = []
                    
                    for i, diff in enumerate(diffs):
                        key_name = angle_keys[i]
                        display_name = ANGLE_NAMES[i]
                        curr_angle = input_data[0][i]
                        ideal_angle = ideal_row[i]
                        abs_diff = abs(diff)
                        
                        # Filtering specific pose angles
                        if key_name in ["left_wrist_angle_bk", "right_wrist_angle_bk"] and pred_pose != "BaddhaKonasana":
                            continue
                        if key_name == "neck_angle_uk" and pred_pose != "UtkataKonasana":
                            continue
                            
                        status = "✅ Within range" if abs_diff <= max_variance else "⚠️ Outside range"
                        
                        table_rows.append({
                            "Joint or region": display_name,
                            "Measured angle (°)": f"{curr_angle:.1f}°",
                            "Reference angle (°)": f"{ideal_angle:.1f}°",
                            "Difference (°)": f"{diff:+.1f}°",
                            "Status": status
                        })
                        
                        if abs_diff > max_variance:
                            if diff < 0:
                                direction = f"**{display_name}** is **{abs_diff:.1f}° below** the reference angle."
                            else:
                                direction = f"**{display_name}** is **{abs_diff:.1f}° above** the reference angle."
                            feedback_items.append(direction)
                    
                    fb_col1, fb_col2 = st.columns([1, 1])
                    
                    with fb_col1:
                        if not feedback_items:
                            st.success("All measured angles are within the selected range.")
                        else:
                            st.warning(f"**Angles outside the selected range ({len(feedback_items)})**")
                            for item in feedback_items:
                                st.markdown(f"- {item}")
                                
                    with fb_col2:
                        # Angle Comparison Chart
                        df_table = pd.DataFrame(table_rows)
                        st.dataframe(df_table, use_container_width=True, hide_index=True)
                        
                    # Visual Angle Bar Chart
                    st.markdown("---")
                    st.subheader("📊 Joint angles")
                    chart_data = pd.DataFrame({
                        "Joint": [r["Joint or region"] for r in table_rows],
                        "Measured angle": [float(r["Measured angle (°)"].replace("°", "")) for r in table_rows],
                        "Reference angle": [float(r["Reference angle (°)"].replace("°", "")) for r in table_rows]
                    }).set_index("Joint")
                    st.bar_chart(chart_data)
                    
                else:
                    st.error("The model could not confidently match your pose to one of the eight supported poses. Try a clearer photo.")
        else:
            st.error("No pose detected. Choose a clear photo that shows your whole body.")
else:
    st.info("Choose a sample pose, upload a photo or take a picture to get started.")

