---
title: Wellness Tourism Package Prediction
emoji: 🌴
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8501
pinned: false
---

# Wellness Tourism Package Prediction

A Streamlit app that predicts whether a customer is likely to purchase the
Wellness Tourism Package for **"Visit with Us"**. The XGBoost model is loaded
directly from the Hugging Face model hub at runtime.

Built as part of an end-to-end MLOps pipeline (data registration → preparation →
training with MLflow tracking → model registration → deployment), orchestrated
with GitHub Actions.
