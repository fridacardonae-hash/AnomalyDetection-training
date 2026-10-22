# Industrial Anomaly Detection Pipeline (Anomalib + OpenVINO)
## 📌 Overview
This project focuses on building and optimizing an industrial anomaly detection pipeline for visual inspection tasks in manufacturing environments.
The main goal is to explore how deep learning models can be efficiently deployed in **resource-constrained systems**, where hardware limitations and long-term usage can impact performance and inference reliability.
---
## 🎯 Objectives
- Develop an anomaly detection system for industrial inspection
- Optimize model performance for real-world deployment
- Evaluate inference speed, memory usage, and accuracy
- Explore deployment using OpenVINO for edge/low-resource environments
---
## 🧠 Key Features
- Anomaly detection using **Anomalib**
- Experiment tracking with **MLflow**
- Model optimization and deployment using **OpenVINO**
- Focus on **industrial constraints** (latency, memory, robustness)
---
## 🏭 Industrial Context
In real manufacturing environments:
- Machines often have **limited computational resources**
- Continuous operation can degrade performance over time
- Running multiple models on shared infrastructure is challenging
This project addresses these issues by optimizing models for:
- Lower memory consumption
- Faster inference
- Stable long-term deployment
---
## ⚙️ Tech Stack
- Python
- Anomalib
- PyTorch
- MLflow
- OpenVINO
- OpenCV
---
## 🧪 Pipeline
1. Data preprocessing
2. Model training (Anomalib)
3. Experiment tracking (MLflow)
4. Model export and optimization (OpenVINO)
5. Model compression (quantization, pruning)
6. Inference evaluation
---
## 📊 Results (to be updated)
| Metric | Baseline | Optimized |
|--------|--------|----------|
| Inference Time | 15-20s | ~3s |
| Memory Usage | 512.9 MB | 502 MB |
---
## 🧠 Optimization Strategy
The performance improvement was achieved through a combination of:
- **Hyperparameter Optimization**
 - Tuned model parameters to improve baseline performance and stability
- **Model Export with OpenVINO**
 - Converted the trained model to OpenVINO Intermediate Representation (IR)
 - Leveraged hardware-specific optimizations for CPU inference
- **Quantization with NNCF**
 - Applied post-training quantization (INT8) using Intel Neural Network Compression Framework (NNCF) to reduce model size and accelerate inference
This multi-stage optimization pipeline enables efficient deployment in industrial environments with limited computational resources.

## 🚀 Future Work
- Deployment on embedded devices
- Real-time inference integration with industrial systems
- Robustness evaluation under long-term operation
---
## 📎 Related Work
Medium article explaining the full pipeline:
👉 https://medium.com/@fridacardonaestrada/building-an-industrial-anomaly-detection-pipeline-with-anomalib-mlflow-and-openvino-ee5e1fd058a9
---
## 👩‍💻 Author
Frida Cardona  
Mechatronics Engineer | Automation & AI for Manufacturing  
Interested in:
- Industrial AI
- Computer Vision
- Efficient ML deployment
