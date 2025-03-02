import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
import cv2
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# Load your trained traffic sign model
try:
    model = load_model('trafic_signs.keras')
except TypeError as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Define traffic sign labels
class_labels = ['Ahead Only', 'All vehicles prohibited', 'Be careful in winter', 'Children', 
                'Crossroads', 'Curve to left', 'Curve to right', 'Cycle Route', 'Double curve',
                'End of Truck Overtaking Prohibition', 'End of a Speed Limit 80', 'Give way',
                'No Entry', 'No overtaking', 'No overtaking by trucks', 'No parking', 
                'No passing vehicles over 3.5 tons', 'No pedestrians', 'No trucks', 
                'Other Hazards', 'Pass onto left', 'Pass onto right', 'Priority Road', 
                'Proceed straight or turn left', 'Proceed straight or turn right', 
                'Road Narrows Near Side', 'Roadworks', 'Roundabout', 'Slippery Road', 
                'Speed Limit 100', 'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30', 
                'Speed Limit 50', 'Speed Limit 60', 'Speed Limit 70', 'Speed Limit 80', 
                'Stop', 'Traffic lights', 'Turn left ahead', 'Turn right ahead', 
                'Uneven Road', 'Wild animals']

# Define the video transformer class
class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.model = model

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr")

        # Preprocess image (resize to model input size)
        processed_image = self.preprocess_image(img)

        # Predict the traffic sign
        prediction = self.model.predict(processed_image)
        predicted_class = np.argmax(prediction, axis=1)[0]

        # Overlay prediction on the video
        cv2.putText(img, f'{class_labels[predicted_class]}', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        return img

    def preprocess_image(self, image):
        image = cv2.resize(image, (32, 32))  # Resize to match model input size
        image = image / 255.0  # Normalize pixel values
        return np.expand_dims(image, axis=0)  # Expand dims for model input

# Streamlit UI
st.title("Traffic Sign Detection 🚦")
st.write("Point your phone camera at a traffic sign!")

webrtc_streamer(
    key="traffic_sign_detection",
    video_transformer_factory=VideoTransformer,
    media_stream_constraints={
        "video": {"facingMode": "environment"}  
    },
)