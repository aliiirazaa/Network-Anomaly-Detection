# Network Anomaly Detection using Machine Learning

This project builds a binary classifier to detect network intrusions using the NSL-KDD dataset. It demonstrates a complete ML pipeline: data loading, preprocessing (encoding categorical features, scaling), training a Random Forest model, evaluation, and saving the model for deployment.

## Dataset
- **Source:** [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html)
- **Description:** Each record represents a network connection with 41 features (e.g., protocol type, service, duration) and a label indicating whether it's normal or a specific attack type.
- **Files used:** `KDDTrain+.txt` (training), `KDDTest+.txt` (testing)

## Requirements
Install dependencies:
```bash
pip install -r requirements.txt
