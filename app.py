import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

model = load_model('trafic_signs.keras')

class_names = [
    'Ahead Only',
    'All vehicles prohibited in both directions',
    'Be careful in winter',
    'Children',
    'Crossroads',
    'Curve to left',
    'Curve to right',
    'Cycle Route',
    'Double curve, first to the left',
    'End of Truck Overtaking Prohibition',
    'End of a Speed Limit 80',
    'Give way',
    'No Entry',
    'No overtaking',
    'No overtaking by trucks',
    'No parking',
    'No passing veh over 3.5 tons',
    'No pedestrians',
    'No trucks',
    'Other Hazards',
    'Pass onto left',
    'Pass onto right',
    'Priority Road',
    'Proceed straight or turn left',
    'Proceed straight or turn right',
    'Road Narrows Near Side',
    'Roadworks',
    'Roundabout',
    'Slippery Road',
    'Speed Limit 100',
    'Speed Limit 120',
    'Speed Limit 20',
    'Speed Limit 30',
    'Speed Limit 50',
    'Speed Limit 60',
    'Speed Limit 70',
    'Speed Limit 80',
    'Stop',
    'Traffic lights',
    'Turn left ahead',
    'Turn right ahead',
    'Uneven Road',
    'Wild animals']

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