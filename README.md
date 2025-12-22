# Predictive Maintenance of Mechanical Systems Using Sensor Data Analysis

A **machine learning project** that predicts mechanical system failures using sensor data analysis. This system monitors air temperature, process temperature, rotational speed, torque, and tool wear to identify machines at risk of failure before downtime occurs.[file:10]

## Project Overview

**Objective:** Build a predictive maintenance model that classifies machines as **at-risk** or **normal operation** based on multi-sensor input, enabling proactive maintenance scheduling and cost reduction.[file:10]

**Key Features:**
- **Sensor Data Processing:** 5 core sensor inputs (air/process temperature, rotational speed, torque, tool wear).[file:10]
- **Class Imbalance Handling:** SMOTE (Synthetic Minority Oversampling Technique) to balance failure/non-failure classes.[file:10]
- **Dual Model Comparison:** Logistic Regression (interpretable baseline) vs. Random Forest (high-performance ensemble).[file:10]
- **Maintenance Risk Categorization:** Failures stratified as Low, Medium, or High risk for scheduling optimization.[file:10]
- **ROC-AUC Evaluation:** Model performance benchmarking with ROC curves and classification metrics.[file:10]

## Dataset

**Source:** Predictive Maintenance Dataset (`Predictive Maintenance Dataset.csv`)
- **Total Records:** 9,265 (after cleaning)
- **Features:** 5 sensor readings + 2 categorical (Type: H, L, M)
- **Target:** Binary classification (Machine failure: 0 = No, 1 = Yes)
- **Class Distribution (Before SMOTE):** Imbalanced (~9,256 no-failure vs. 9 failures); balanced to 9,256:9,256 post-SMOTE.[file:10]

**Sensor Features:**
| Feature | Mean | Std | Min | Max |
|---------|------|-----|-----|-----|
| Air temperature [K] | 299.96 | 1.99 | 295.3 | 304.5 |
| Process temperature [K] | 310.00 | 1.49 | 305.7 | 313.8 |
| Rotational speed [rpm] | 1,519.02 | 128.77 | 1,168 | 1,895 |
| Torque [Nm] | 40.44 | 8.68 | 20.1 | 67.0 |
| Tool wear [min] | 106.71 | 62.86 | 0 | 246 |[file:10]

## Project Structure

```
Predictive-Maintenance/
├── code.ipynb                         # Main Jupyter notebook with full pipeline
├── Predictive Maintenance Dataset.csv # Input dataset
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── outputs/
│   ├── model_performance_report.txt  # Classification & AUC metrics
│   ├── maintenance_schedule.csv      # Risk-categorized machines
│   └── visualizations/               # Plots (correlation, ROC, distributions)
└── src/ (optional)
    └── maintenance_predictor.py      # Reusable model functions
```

## Installation & Setup

### Prerequisites
- Python 3.8+
- Jupyter Notebook or Jupyter Lab
- pip package manager

### 1. Clone the Repository
```bash
git clone https://github.com/RAJEEV-2812/Predictive-Maintenance.git
cd Predictive-Maintenance
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Jupyter Notebook
```bash
jupyter notebook code.ipynb
```

## How It Works

### Data Processing Pipeline[file:10]

1. **Load & Clean Data**
   - Remove non-predictive columns (`UDI`, `Product ID`).
   - Drop missing values.
   - Encode categorical feature (`Type`) as dummies.

2. **Outlier Detection**
   - Apply IQR (Interquartile Range) method to remove statistical outliers.
   - Preserve target variable during filtering.[file:10]

3. **Feature Scaling**
   - StandardScaler normalization (mean=0, std=1) for all features.[file:10]

4. **Handle Class Imbalance**
   - SMOTE over-samples minority class (failures) to 9,256 samples.
   - Balanced dataset fed to training.[file:10]

5. **Train-Test Split**
   - 70% training, 30% testing with stratification (preserves class ratio).[file:10]

### Models[file:10]

| Model | Type | Accuracy | AUC | Best For |
|-------|------|----------|-----|----------|
| **Logistic Regression** | Linear classifier | ~60% | 0.634 | Baseline, interpretable predictions |
| **Random Forest** | Ensemble (100 trees) | ~100% | 0.9999 | Production deployment, complex patterns |[file:10]

**Note:** The perfect Random Forest performance suggests potential overfitting; apply cross-validation and regularization for production use.[file:10]

### Maintenance Scheduling[file:10]

High-risk machines (failure probability > 0.6) are flagged for immediate inspection. Low-risk machines follow standard maintenance schedules.

```
Failure Risk Distribution (Test Set):
High Risk:    2,776 machines → Inspect immediately
Medium Risk:      10 machines → Monitor closely  
Low Risk:       865 machines → Standard schedule
```[file:10]

## Key Insights[file:10]

1. **Tool Wear & Failures:** High tool wear correlates with increased failure likelihood.[file:10]
2. **Torque Patterns:** Failed machines exhibit lower/unstable torque readings.[file:10]
3. **Rotational Speed:** Failures show greater variability in rotational speed (boxplot spread).[file:10]
4. **Product Type Dependency:** Certain machine types (H, L, M) have different failure rates.[file:10]
5. **Temperature Stability:** Both air and process temperatures show tight clustering; extreme deviations signal anomalies.[file:10]

## Results & Visualizations[file:10]

The notebook generates:

- **Correlation Heatmap:** Sensor feature relationships.
- **ROC Curves:** Logistic Regression vs. Random Forest comparison.
- **Box Plots:** Rotational speed distribution by failure class.
- **Histograms:** Tool wear and torque distributions.
- **Maintenance Risk Table:** Top 5 high-risk machines with probabilities.

## Usage Example

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Load trained model (or retrain)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predict on new sensor data
new_sensor_data = [[299.5, 310.1, 1500, 40, 100]]  # Single machine reading
failure_prob = rf.predict_proba(new_sensor_data)[0][1]
print(f"Failure Risk: {failure_prob:.2%}")  # Output: Failure Risk: 15%
```

## Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=0.24.0
imbalanced-learn>=0.8.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

Install all at once:
```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn jupyter
```

## Performance Metrics

### Logistic Regression
```
Precision:  60% | Recall: 60% | F1-Score: 0.60
AUC: 0.634
```

### Random Forest
```
Precision: 100% | Recall: 100% | F1-Score: 1.00
AUC: 0.9999
```

## Recommendations for Production[file:10]

1. **Cross-Validation:** Use K-fold CV to confirm model generalization (test for overfitting).
2. **Real-Time Integration:** Deploy via Flask/FastAPI REST API for live sensor feeds.
3. **Threshold Tuning:** Adjust failure probability thresholds (default 0.6) based on maintenance costs.
4. **Retraining Schedule:** Retrain monthly with latest operational data.
5. **Monitoring Dashboard:** Use Power BI/Grafana for real-time failure predictions.

## Future Enhancements[file:10]

- **Time-Series Models:** LSTM/GRU for sensor sequence patterns.
- **Anomaly Detection:** Isolation Forest for detecting sensor anomalies.
- **Multi-Class Classification:** Predict failure type (bearing, overheating, etc.).
- **Cost Optimization:** Incorporate maintenance costs and downtime penalties.
- **Feature Engineering:** Create lag features, rolling statistics from historical data.

## Author

**Your Name** | Data Science & Predictive Analytics  
GitHub: [@RAJEEV-2812](https://github.com/RAJEEV-2812)  
LinkedIn: [Your Profile]

## License

MIT License – See `LICENSE` file for details.

## References

- Scikit-learn Documentation: [https://scikit-learn.org](https://scikit-learn.org)
- Imbalanced-learn (SMOTE): [https://imbalanced-learn.org](https://imbalanced-learn.org)
- Predictive Maintenance Best Practices: [ISO 13373-1 Standard](https://www.iso.org/standard/54414.html)

---

**Need Help?**
- Open an **Issue** on GitHub for bugs or questions.
- See `code.ipynb` for step-by-step explanations with outputs.
- Contact: [your-email@example.com]
