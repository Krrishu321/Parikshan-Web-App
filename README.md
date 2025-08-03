# 🌾 Parikshan - Crop Disease Detection, Crop & Fertilizer Recommendation System

*Parikshan* is an integrated deep learning-based web platform that brings precision agriculture to farmers' fingertips. It helps identify crop diseases using advanced image processing, recommends suitable crops based on environmental factors, and provides accurate fertilizer guidance — all through a responsive and visually modern web interface.

---

## 👥 Project Contributors

- *Krishna Singh*
- *Priyanshu Verma*
- *Umesh Kumar*
- *Guided by:* Mrs. Shruti Jain, Assistant Professor, Department of MCA, AKGEC, Ghaziabad

---

## 🎯 Project Objective

To build an all-in-one intelligent farming assistant that can:
- Detect diseases in crop leaves through image analysis.
- Suggest the most suitable crops for cultivation based on soil and weather.
- Recommend fertilizers to maximize yield and maintain soil health.

---

## 🌟 Core Functionalities

### 🌿 1. Crop Disease Detection
- Upload an image of a crop leaf to identify potential diseases.
- Detects multiple diseases using trained CNN models like ResNet-50, VGG-16, and VGG-19.
- Supports crops such as Tomato, Potato, Apple, and Corn.
- Provides treatment suggestions for detected diseases.

### 🌱 2. Crop Recommendation System
- Uses input like soil type, temperature, humidity, and NPK values.
- Recommends the most suitable crop to grow in given conditions.

### 🧪 3. Fertilizer Recommendation
- Suggests fertilizers based on selected crop and soil condition.
- Helps improve productivity while minimizing excess use of chemicals.

### 💻 4. Web Interface & UX
- Designed with HTML, CSS, JavaScript, and Bootstrap.
- Responsive, smooth animations, and clean user experience.
- Easy to use for non-technical users, even on mobile devices.

---

## 🧠 Model Performance

| Crop    | Accuracy | F1 Score |
|---------|----------|----------|
| Apple   | 91%      | 0.91     |
| Corn    | 94%      | 0.94     |
| Grapes  | 95%      | 0.95     |
| Potato  | 98%      | 0.98     |
| Tomato  | 87%      | 0.87     |

---

## 📁 Project Structure


PARIKSHAN-WEBAPP/
├── dataset/           # Sample datasets
├── models/            # Trained models (.h5)
├── static/            # JS, CSS, images
├── templates/         # HTML templates
├── uploads/           # Uploaded leaf images
├── app.py             # Flask application
├── functions.py       # Prediction logic
└── requirements.txt   # Python dependencies


---

## ⚙ Installation & Setup

### Prerequisites
- Python 3.7+
- pip

### Steps
bash
git clone https://github.com/your-username/parikshan-webapp.git
cd parikshan-webapp
pip install -r requirements.txt


### Run the App
bash
python app.py

Then open http://127.0.0.1:5000/ in your browser.

---

## 📬 Contact

📧 Krishna Singh – krishna2314016@akgec.ac.in  
📧 Priyanshu Verma – priyanshu2314003@akgec.ac.in  
📧 Umesh Kumar – umesh2314022@akgec.ac.in

---

## 📌 Acknowledgments

- TensorFlow & Keras for machine learning libraries  
- Kaggle datasets (PlantVillage, Soil/Fertilizer data)  
- AKGEC Faculty support  
- OpenAI tools used during development

---

## 📜 License

This project is created for educational and research purposes only.

---

© 2025 Parikshan – MCA Final Year Project, AKGEC Ghaziabad
