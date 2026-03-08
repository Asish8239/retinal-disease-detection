# 👁️ Diabetic Retinopathy Detection using Deep Learning

## 📌 Project Overview

Diabetic Retinopathy (DR) is a diabetes-related eye disease that can lead to blindness if not detected early. This project implements an **AI-based screening system** that analyzes retinal fundus images and predicts whether **Diabetic Retinopathy is present or not**.

The system uses a **custom Convolutional Neural Network (CNN)** optimized for **CPU-based training**, making it suitable for academic environments with limited computational resources.

---

## 🎯 Objectives

* To build an end-to-end Deep Learning pipeline for DR screening
* To classify retinal images into **Normal** and **Diabetic Retinopathy**
* To deploy the trained model using a **Streamlit web application**
* To demonstrate practical application of CNNs in medical image analysis

---

## 🧠 Model Details

* **Type:** Binary Classification (Normal vs DR)
* **Architecture:** Custom CNN (CPU-friendly)
* **Input Size:** 224 × 224 RGB images
* **Loss Function:** Binary Crossentropy
* **Optimizer:** Adam
* **Training Accuracy:** ~87%
* **Validation Accuracy:** ~89%

The custom CNN was chosen over heavy pre-trained models (like EfficientNet) to ensure effective learning under CPU constraints.

---

## 📂 Dataset

* **Source:** Kaggle (APTOS / Resized DR Dataset)
* **Classes Used:**

  * `0` → Normal Retina (No_DR)
  * `1` → Diabetic Retinopathy (Mild, Moderate, Severe, Proliferative)

### Dataset Structure

```
data/
└── binary/
    ├── 0/   # Normal retina images
    └── 1/   # DR affected retina images
```

---

## ⚙️ Project Structure

```
Retinal_Disease_Detection/
├── app.py                 # Streamlit web app
├── train.py               # Model training script
├── evaluate.py            # Model evaluation script
├── models/
│   └── dr_binary_model.h5 # Trained CNN model
├── data/
│   └── binary/
│       ├── 0/
│       └── 1/
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run the Project

### 1️⃣ Activate Virtual Environment

```powershell
cd C:\projects\Retinal_Disease_Detection
venv\Scripts\activate
```

### 2️⃣ Train the Model (Optional)

```powershell
python train.py
```

### 3️⃣ Run the Application

```powershell
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

---

## 🖥️ Application Features

* Upload retinal fundus images (`.jpg`, `.png`, `.jpeg`)
* Real-time prediction with confidence score
* Clear classification output:

  * ✅ Normal Retina
  * 🔴 Diabetic Retinopathy Detected
* User-friendly interface built with Streamlit

---

## 📊 Results

| Metric              | Value |
| ------------------- | ----- |
| Training Accuracy   | ~87%  |
| Validation Accuracy | ~89%  |

The model demonstrates strong generalization and clear differentiation between normal and DR images.

---

## ⚠️ Disclaimer

This system is **intended for screening and educational purposes only** and should **not be used as a substitute for professional medical diagnosis**.

---

## 🎓 Academic Relevance

* Demonstrates practical use of CNNs in healthcare
* Suitable for mini-projects, final-year projects, and demos
* Shows complete ML pipeline: data → model → deployment

---

## 👤 Author

**Asish Samiraju**
Undergraduate | Front-End Development & Data Analytics Enthusiast

---

## 🏁 Conclusion

This project successfully implements a deep learning–based Diabetic Retinopathy screening system that works efficiently on CPU, achieves high accuracy, and provides a deployable web interface. It highlights how AI can assist in early medical screening under real-world constraints.

---

⭐ *Feel free to fork, experiment, and improve the model further using GPU or advanced architectures.*
