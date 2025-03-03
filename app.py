import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

model = load_model('trafic_signs.keras')

def process_image(img):
    img = img.convert('RGB')  
    img = img.resize((32, 32)) 
    img = np.array(img)  
    img = img / 255.0  
    img = np.expand_dims(img, axis=0) 
    return img


class_names = ['Speed Limit 20', 'Speed Limit 30', 'Speed Limit 50', 'Speed Limit 60', 'Speed Limit 70', 'Speed Limit 80',
               'End of a Speed Limit 80', 'Speed Limit 100', 'Speed Limit 120', 'Speed Limit 100', 'No overtaking by trucks',
               'Crossroads', 'Priority Road', 'Give way', 'Stop', 'All vehicles prohibited in both directions', 'No trucks',
               'No Entry', 'Other Hazards', 'Curve to left', 'Curve to right', 'Double curve, first to the left', 'Uneven Road', 
               'Slippery Road', 'Road Narrows Near Side', 'Roadworks', 'Traffic lights', 'No pedestrians', 'Children', 'Cycle Route',
               'Be careful in winter', 'Wild animals', 'No parking', 'Turn right ahead', 'Turn left ahead', 'Ahead Only',
               'Proceed straight or turn right', 'Proceed straight or turn left', 'Pass onto right', 'Pass onto left',
               'Roundabout', 'No overtaking', 'End of Truck Overtaking Prohibition']

st.title("Traffic Sign Detection 🚦")
st.write('Upload a traffic sign image and the model will detect it.')

img = st.file_uploader('Select an image', type=['jpg', 'jpeg', 'png'])


if img is not None:
    img = Image.open(img)
    st.image(img, caption='Uploaded Image')

    image = process_image(img)

    predictions = model.predict(image)
    predicted_class = np.argmax(predictions)  
    predicted_prob = predictions[0][predicted_class]  

    st.subheader(f"Prediction: {class_names[predicted_class]}")
    st.write(f"Confidence: {predicted_prob * 100:.2f}%")

    st.write("Prediction Probabilities for Each Class:")
    probabilities = predictions[0]
    prob_dict = {class_names[i]: probabilities[i] for i in range(len(class_names))}
    
    # Plot settings
    sns.set(style="white")  # Clean style with no grid background

    # Create the figure
    fig, ax = plt.subplots(figsize=(12, 8))  # Adjust figure size for better readability

    # Plot the bar chart
    ax.bar(list(prob_dict.keys()), list(prob_dict.values()), color='#197339', edgecolor='black')
    ax.set_ylabel('Probability', fontsize=14)
    ax.set_title('Prediction Probabilities for Each Class', fontsize=20)

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=90, ha='right', fontsize=15)

    # Annotate bars with percentage values
    for index, value in enumerate(prob_dict.values()):
        ax.text(index, value, f'{value * 100:.0f}%', va='bottom', ha='center', fontsize=10)

    # Remove background grid and spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.grid(False)

    # Adjust layout to prevent clipping
    fig.tight_layout()

    # Display the plot in Streamlit
    st.pyplot(fig)
    
