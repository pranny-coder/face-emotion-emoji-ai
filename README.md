# 😄 Facial Emotion Recognition & Emoji Predictor

## 📌 Overview
This project is a real-time facial emotion recognition system that detects human emotions from a live webcam feed and displays corresponding emojis.

A Convolutional Neural Network (CNN) was trained from scratch on the FER-2013 dataset to classify facial expressions into different emotion categories.  
The trained deep learning model is integrated with OpenCV to perform real-time emotion detection using a webcam.

This project demonstrates practical use of deep learning and computer vision in a real-world application.

---

## 🚀 Features
- Real-time face detection using OpenCV  
- Emotion prediction using trained CNN model  
- Displays emotion label and emoji beside face  
- Trained on FER-2013 facial expression dataset  
- Live webcam-based prediction  
- Built and trained completely from scratch  
- Interactive and real-time AI system  

---

## 🧠 Technologies Used
- Python  
- TensorFlow / Keras  
- OpenCV  
- NumPy  
- CNN (Convolutional Neural Network)  

---

## 📂 Project Structure
```
face-emotion-emoji-ai/
│
├── emoji_predictor.py      # Real-time emotion + emoji prediction
├── train_model.py          # CNN model training script
├── emojis/                 # Emoji images for each emotion
├── emotion_model.h5        # Trained model (not uploaded if large)
├── train/                  # Training dataset (not uploaded)
└── test/                   # Test dataset (not uploaded)
```

---

## 🧠 Model Details
The CNN model was trained on grayscale facial images resized to **48×48** pixels and classifies emotions into 7 categories:

- Angry  
- Disgust  
- Fear  
- Happy  
- Sad  
- Surprise  
- Neutral  

Model architecture includes:
- Convolution layers  
- MaxPooling layers  
- Dense layers  
- Dropout for regularization  

The model was trained on the FER-2013 dataset containing thousands of labeled facial emotion images.

---

## ▶️ How to Run

### 1. Clone repository
```bash
git clone https://github.com/pranny-coder/face-emotion-emoji-ai.git
cd face-emotion-emoji-ai
```

### 2. Install dependencies
```bash
pip install opencv-python tensorflow numpy matplotlib
```

### 3. Run the project
```bash
python emoji_predictor.py
```

Press **q** to close the webcam window.

---

## 🎯 Future Improvements
- Improve model accuracy using deeper CNN  
- Deploy as a web application  
- Add more emotion classes  
- Optimize real-time performance  
- Add face recognition + emotion tracking  

---

## 👨‍💻 Author
Built as part of Machine Learning & Computer Vision learning journey for internship preparation.
