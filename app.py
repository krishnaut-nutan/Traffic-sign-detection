import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

model = load_model('trafic_signs.keras')

class_names = ["Speed Limit 20", "Speed Limit 30", "Speed Limit 50", "Speed Limit 60", "Speed Limit 70", "Speed Limit 80", 
               "End of a Speed Limit 80", "Speed Limit 100", "Speed Limit 120", "No overtaking by trucks", 
               "No passing veh over 3.5 tons", "Crossroads", "Priority Road", "Give way", "Stop", 
               "All vehicles prohibited in both directions", "No trucks", "No Entry", "Other Hazards", 
               "Curve to left", "Curve to right", "Double curve, first to the left", "Uneven Road", 
               "Slippery Road", "Road Narrows Near Side", "Roadworks", "Traffic lights", "No pedestrians", 
               "Children", "Cycle Route", "Be careful in winter", "Wild animals", "No parking", 
               "Turn right ahead", "Turn left ahead", "Ahead Only", "Proceed straight or turn right", 
               "Proceed straight or turn left", "Pass onto right", "Pass onto left", "Roundabout", 
               "No overtaking", "End of Truck Overtaking Prohibition"]

def process_image(img):
    img = img.convert('RGB')
    img = img.resize((32, 32))
    img = np.array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

st.title("Traffic Sign Detection 🚦")
st.write('Upload a traffic sign image and the model will detect it.')

img = st.file_uploader('Select an image', type=['jpg', 'jpeg', 'png'])

if img is not None:
    img = Image.open(img)
    st.image(img, caption='Uploaded Image', width=200)

    image = process_image(img)

    predictions = model.predict(image)
    predicted_class = np.argmax(predictions)
    predicted_prob = predictions[0][predicted_class]

    st.subheader("Prediction Results")
    st.write(f"**Predicted Class:** {class_names[predicted_class]}")
    st.write(f"**Confidence:** {predicted_prob * 100:.2f}%")