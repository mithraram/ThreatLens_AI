# 🛡️ ThreatLens AI
### Intelligent Cybersecurity Threat Detection System

ThreatLens AI is a machine-learning-based cybersecurity dashboard designed to analyze network traffic datasets and identify potentially suspicious activities.

## 🚀 Features

- Network traffic analysis
- Machine learning-based threat detection
- Threat alerts and severity classification
- Interactive dashboard
- Traffic explorer with filtering
- Model performance evaluation
- Feature importance visualization
- CSV upload and analysis
- Export analyzed results

## 🧠 Machine Learning

The project evaluates multiple machine learning algorithms:

- Random Forest
- Isolation Forest
- Local Outlier Factor (LOF)
- One-Class SVM

**Selected Model:** Random Forest

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 90.92% |
| Precision | 98.44% |
| Recall | 88.05% |
| F1 Score | 92.96% |
| False Positive Rate | 2.97% |

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib
- Joblib
- Git and GitHub

## 📂 Project Structure

```text
ThreatLens_AI/
├── app.py
├── app_phase3.py
├── app_backup.py
├── requirements.txt
├── src/
│   ├── prepare_data.py
│   ├── preprocess_data.py
│   ├── train_model.py
│   ├── compare_models.py
│   └── phase2_model_evaluation.py
├── models/
├── data/
└── .gitignore
```

## ▶️ Run Locally

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Add the required UNSW-NB15 dataset and trained model files locally.
5. Run the dashboard:

```bash
streamlit run app_phase3.py
```

## 📁 Dataset

This project uses the UNSW-NB15 network traffic dataset for machine learning evaluation and threat analysis.

## ⚠️ Project Scope

ThreatLens AI currently focuses on offline dataset analysis and uploaded CSV files. It does not perform live network monitoring or active attack prevention.

## 👩‍💻 Developer

**R. Sangamithra**

B.E. Computer Science and Engineering

GitHub: https://github.com/mithraram

## 📌 Project Status

Phase 3 – Interactive Streamlit Dashboard
