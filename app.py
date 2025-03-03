import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load the model
model = load_model('trafic_signs.keras')

# Class names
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

# Function to preprocess the image
def process_image(img):
    img = img.convert('RGB')  # Ensure RGB format
    img = img.resize((32, 32))  # Resize to match model input
    img = np.array(img)  # Convert to numpy array
    img = img / 255.0  # Normalize pixel values
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Streamlit app
st.title("Traffic Sign Detection 🚦")
st.write('Upload a traffic sign image and the model will detect it.')

# Upload image
img = st.file_uploader('Select an image', type=['jpg', 'jpeg', 'png'])

if img is not None:
    # Open and display the uploaded image
    img = Image.open(img)
    st.image(img, caption='Uploaded Image', use_column_width=True)

    # Preprocess the image
    image = process_image(img)

    # Make predictions
    predictions = model.predict(image)
    predicted_class = np.argmax(predictions)  # Get the predicted class index
    predicted_prob = predictions[0][predicted_class]  # Get the predicted probability

    # Display the predicted class and confidence
    st.subheader("Prediction Results")
    st.write(f"**Predicted Class:** {class_names[predicted_class]}")
    st.write(f"**Confidence:** {predicted_prob * 100:.2f}%")

    # Optional: Display actual class (if known)
    actual_class = st.selectbox("Select the actual class (if known)", class_names)
    if actual_class:
        st.write(f"**Actual Class:** {actual_class}")
        if actual_class == class_names[predicted_class]:
            st.success("✅ Prediction is correct!")
        else:
            st.error("❌ Prediction is incorrect.")