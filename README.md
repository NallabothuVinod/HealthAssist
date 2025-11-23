# HealthAssist 🩺✨  
*AI-Powered Personal Healthcare Web Application*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-18.2.0-blue)](https://reactjs.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3%2B-green)](https://flask.palletsprojects.com/)

*HealthAssist* is an innovative AI-powered web platform that brings advanced healthcare diagnostics to your home. It enables users to assess symptoms, detect skin diseases via image upload, predict heart disease risk, and analyze medical reports using text or voice — all with privacy-first design and secure log storage.

---

### 🚀 Features
- *Symptom-based Disease Prediction* using Machine Learning (TensorFlow)
- *Skin Disease Detection* with OpenCV (e.g., eczema, melanoma detection)
- *Heart Disease Risk Assessment* based on medical parameters
- *Medical Report Analysis* via Text & Speech (Google Speech-to-Text + Hugging Face NLP)
- *Secure User Authentication* (JWT + OAuth2 – Google/Apple Login)
- *AES-Encrypted Log Storage* in MongoDB
- *Responsive & Modern UI* built with React.js
- *Real-time Cloud Sync* using Firebase

---

### 🛠 Tech Stack

| Layer         | Technology                              |
|--------------|------------------------------------------|
| Frontend     | React.js, Filepond, React Webcam         |
| Backend      | Flask (Python), REST API                 |
| Database     | MongoDB, Firebase                        |
| AI/ML        | TensorFlow, OpenCV, Hugging Face Transformers |
| Speech       | Google Cloud Speech-to-Text              |
| Security     | AES Encryption, JWT, OAuth2              |
| Deployment   | Docker (optional), Vercel/Netlify + Render/Heroku |

---

### 📋 Prerequisites

- Python 3.9+
- Node.js 16+
- MongoDB (Local or MongoDB Atlas)
- Firebase Project (for auth & storage)
- Google Cloud Speech-to-Text API Key

---

### ⚙ Installation & Setup

#### 1. Clone the Repository
```bash
git clone https://github.com/your-username/HealthAssist.git
cd HealthAssist
