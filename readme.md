# 🛰️ AstroSentinel: NASA Asteroid Intelligence Platform

An engineering project developed to predict potentially hazardous Near-Earth Objects (NEOs). The application utilizes an optimized XGBoost machine learning model connected to a Streamlit UI portal and a real-time NASA JPL live-feed API.

## 📁 Repository Structure
* `app.py` - The Streamlit interactive user interface dashboard.
* `train_model.py` - The backend training routine script using scikit-learn.
* `asteroid_model.pkl` - The trained, serialized model pipeline artifact.
* `requirements.txt` - Dependency file for reproduction.

## 🚀 Setup & Execution Instructions
1. Install the required libraries:
```bash
   pip install -r requirements.txt