import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from tensorflow.keras.preprocessing import image

app = Flask(__name__, 
            template_folder='../frontend', 
            static_folder='static')

# Create necessary folders automatically
os.makedirs('static/uploads', exist_ok=True)

# Load the Functional API model
MODEL_PATH = 'model/brain_tumor_model_v3.keras'
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error: {e}. Ensure {MODEL_PATH} exists.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400
        
    file = request.files['file']
    filepath = os.path.join('static/uploads', file.filename)
    file.save(filepath)

    # 1. Preprocess the image exactly like training
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)

    # 2. Prediction
    prediction_prob = model.predict(img_array)[0][0]
    
    # Calculate Label and Confidence
    if prediction_prob > 0.5:
        label = "Tumor Detected"
        confidence = prediction_prob
    else:
        label = "No Tumor Detected"
        confidence = 1 - prediction_prob

    # 3. Return to HTML (Ensure these variable names match your index.html)
    return render_template('index.html',
                           prediction=label,
                           confidence=round(float(confidence) * 100, 2),
                           img_path=f"/static/uploads/{file.filename}")

if __name__ == '__main__':
    app.run(debug=True)