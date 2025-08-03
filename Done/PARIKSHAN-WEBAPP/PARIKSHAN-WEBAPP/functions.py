# 📌 Import Required Libraries
import os
import pickle
import numpy as np
import cv2  # OpenCV for Image Processing
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model

# 🔍 Define Base Directory
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# 📂 Cache for Loaded Models (to avoid reloading)
MODEL_CACHE = {}

def get_model(path):
    """🔄 Load and cache the deep learning model."""
    if path in MODEL_CACHE:
        return MODEL_CACHE[path]
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"🚨 Model file not found: {path}")

    model = load_model(path, compile=False)
    MODEL_CACHE[path] = model
    return model

def preprocess_image(image_path):
    """📷 Load, resize, denoise, and normalize image for model prediction"""
    try:
        image = load_img(image_path, target_size=(224, 224))  # Resize
        image = img_to_array(image)  # Convert to array

        # 🧹 Apply Gaussian Blur to remove noise
        image = cv2.GaussianBlur(image, (5, 5), 0)  # Kernel size (5x5)

        # Normalize pixel values (0 to 1)
        image = image / 255.0  
        image = np.expand_dims(image, axis=0)  # Expand dimensions for model input
        
        return image
    except Exception as e:
        return f"⚠️ Error in image preprocessing: {str(e)}"

def img_predict(path, crop):
    """🌱 Predict crop disease from the uploaded image with full prediction list."""
    if crop not in crop_diseases_classes:
        return None, None, "❌ Invalid crop selected"

    model_path = os.path.join(BASE_DIR, 'models', 'DL_models', f'{crop}_model.h5')
    if not os.path.exists(model_path):
        return None, None, "❌ Model file not found"

    image = preprocess_image(path)
    if isinstance(image, str):  # error in preprocessing
        return None, None, image

    try:
        model = get_model(model_path)
        preds = model.predict(image)[0]
    except Exception as e:
        return None, None, f"⚠️ Error in model prediction: {str(e)}"

    confidence = np.max(preds)
    if confidence < 0.2:
        return None, None, "❌Confidence too low: Unable to identify crop disease. Please check the image."

    crop_classes = crop_diseases_classes[crop]
    prediction_list = []

    for i, prob in enumerate(preds):
        label = crop_classes[i][1].replace("_", " ")
        prediction_list.append((label, float(prob)))

    # Sort by confidence descending
    prediction_list.sort(key=lambda x: x[1], reverse=True)

    return prediction_list, confidence, None


def get_diseases_classes(crop, prediction):
    """📋 Map predicted class index to the corresponding disease name."""
    if crop not in crop_diseases_classes:
        return f"❌ Unknown crop: {crop}"
    
    crop_classes = crop_diseases_classes[crop]

    try:
        prediction = int(prediction)  # Ensure the prediction is an integer
    except ValueError:
        return f"⚠️ Invalid prediction value: {prediction}"

    if prediction >= len(crop_classes):
        return f"⚠️ Prediction index {prediction} out of range for {crop}."
    
    return crop_classes[prediction][1].replace("_", " ")

# -------------------- 🌾 Crop Recommendation --------------------

def get_crop_recommendation(features):
    """📊 Predict the best crop based on soil and environmental parameters."""
    scaler_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'crop_scaler.pkl')
    model_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'crop_model.pkl')

    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        return "❌ Scaler or Model file missing for crop recommendation."

    with open(scaler_path, 'rb') as f:
        crop_scaler = pickle.load(f)
    with open(model_path, 'rb') as f:
        crop_model = pickle.load(f)

    # 🔢 Normalize the input features
    scaled_features = crop_scaler.transform(np.array(features).reshape(1, -1))
    prediction = crop_model.predict(scaled_features)[0]
    
    return crops[prediction]

# -------------------- 🧪 Fertilizer Recommendation --------------------

def get_fertilizer_recommendation(num_features, cat_features):
    """📊 Predict the best fertilizer based on soil and crop types."""
    scaler_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'fertilizer_scaler.pkl')
    model_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'fertilizer_model.pkl')

    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        return "❌ Scaler or Model file missing for fertilizer recommendation."

    with open(scaler_path, 'rb') as f:
        fertilizer_scaler = pickle.load(f)
    with open(model_path, 'rb') as f:
        fertilizer_model = pickle.load(f)

    # 🔢 Normalize numerical features
    scaled_features = fertilizer_scaler.transform(np.array(num_features).reshape(1, -1))
    cat_features = np.array(cat_features).reshape(1, -1)
    
    # 🔄 Concatenate numerical and categorical features
    item = np.concatenate([scaled_features, cat_features], axis=1)

    prediction = fertilizer_model.predict(item)[0]
    return fertilizer_classes[prediction]

# -------------------- 📜 Class Mappings --------------------

# 🌿 Crop Disease Mapping (Class Labels for Each Crop)
crop_diseases_classes = {'strawberry': [(0,'healthy' ), (1,'Leaf_scorch')],

			   'potato': [(0, 'Early_blight'),
				 (1, 'Late_blight'),
				 (2, 'healthy')],

			   'corn': [(0, 'Cercospora_leaf_spot Gray_leaf_spot'),
				 (1, 'Common_rust_'),
				 (2, 'Northern_Leaf_Blight'),
				 (3, 'healthy')],

			   'apple': [(0, 'Apple_scab'),
				 (1, 'Black_rot'),
				 (2, 'Cedar_apple_rust'),
				 (3, 'healthy')],

			   'cherry': [(0, 'healthy'),
				 (1, 'Powdery_mildew' )],

			   'grape': [(0, 'Black_rot'),
				 (1, 'Esca_(Black_Measles)'),
				 (2, 'Leaf_blight_(Isariopsis_Leaf_Spot)'),
				 (3, 'healthy')],

			   'peach': [(0, 'healthy' ), (1, 'Bacterial_spot')],

			   'pepper': [(0, 'Bacterial_spot'),
				 (1, 'healthy')],
				
			   'tomato': [(0, 'Bacterial_spot'),
				 (1, 'Early_blight'),
				 (2, 'Late_blight'),
				 (3, 'Leaf_Mold'),
				 (4, 'Septoria_leaf_spot'),
				 (5, 'Spider_mites Two-spotted_spider_mite'),
				 (6, 'Target_Spot'),
				 (7, 'Tomato_Yellow_Leaf_Curl_Virus'),
				 (8, 'Tomato_mosaic_virus'),
				 (9, 'healthy')]}
# 📋 List of Crops for Recommendation
crop_list = list(crop_diseases_classes.keys())

crops = ['apple', 'banana', 'blackgram', 'chickpea', 'coconut', 'coffee', 'cotton', 'grapes', 'jute', 
         'kidneybeans', 'lentil', 'maize', 'mango', 'mothbeans', 'mungbean', 'muskmelon', 'orange', 
         'papaya', 'pigeonpeas', 'pomegranate', 'rice', 'watermelon']

# 🌱 Soil Types Available
soil_types = ['Black', 'Clayey', 'Loamy', 'Red', 'Sandy']

# 🌾 Crop Types for Fertilizer Recommendation
Crop_types = ['Barley', 'Cotton', 'Ground Nuts', 'Maize', 'Millets', 'Oil seeds', 'Paddy', 
              'Pulses', 'Sugarcane', 'Tobacco', 'Wheat']

# 🧪 Fertilizer Types
fertilizer_classes = [
    '10-26-26 (High Phosphorus NPK)',
    '14-35-14 (Balanced NPK)',
    '17-17-17 (Complete NPK)',
    '20-20 (Moderate NPK)',
    '28-28 (Balanced NPK)',
    'DAP (Di-Ammonium Phosphate, High Phosphorus)',
    'Urea']
