# Predictive Maintenance of Mechanical Systems Using Sensor Data Analysis

MSc Data Science thesis project (University of Europe for Applied Sciences, Berlin, 2025).

The project predicts machine failure from five sensor readings and ranks machines by failure risk, so maintenance can be planned before a breakdown.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset** ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)): 10,000 synthetic records of a milling process.

| Feature | Description |
| --- | --- |
| Type | Product quality: L, M or H |
| Air temperature [K] | Ambient temperature |
| Process temperature [K] | Temperature during the process |
| Rotational speed [rpm] | Tool speed |
| Torque [Nm] | Load on the tool |
| Tool wear [min] | Minutes of tool use |
| Machine failure | Target: 1 = failure, 0 = no failure |

The dataset also has five failure-mode columns (TWF, HDF, PWF, OSF, RNF). They are removed before modelling because they directly reveal the target.

## Method

1. **Clean:** drop the ID columns and the failure-mode columns, and one-hot encode `Type`. No outlier removal, because failures in this data are often extreme values.
2. **Feature engineering:** add mechanical power (torque × angular speed) and the process-minus-air temperature difference.
3. **Split first:** a stratified 70/30 train/test split before any scaling or oversampling.
4. **Pipeline:** `StandardScaler` → `SMOTE` → model, inside an imbalanced-learn pipeline, so SMOTE only ever sees training data.
5. **Models:** Logistic Regression (baseline) and Random Forest.
6. **Evaluation:** 5-fold stratified cross-validation on the training set, then one final test on the untouched test set, using recall, precision, F1, ROC-AUC and PR-AUC.
7. **Maintenance ranking:** each test machine gets a failure probability and a Low / Medium / High risk category, saved to `maintenance_schedule.csv`.

## Results

The dataset has 339 failures in 10,000 records (3.4%). The test set (30%) holds 3,000 machines, 102 of them failures. Failure is the positive class.

**Final test set (threshold 0.5):**

| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.80 | 0.18 | 0.29 | 0.92 | 0.42 |
| Random Forest | 0.83 | 0.57 | 0.68 | 0.98 | 0.82 |

**5-fold cross-validation on the training set (mean ± std):** Random Forest recall 0.81 ± 0.06, precision 0.61 ± 0.05, PR-AUC 0.81 ± 0.04; Logistic Regression recall 0.82 ± 0.04, precision 0.18 ± 0.01, PR-AUC 0.49 ± 0.04.

**Maintenance ranking:** the Random Forest flags 118 of the 3,000 test machines as High risk. These include 80 of the 102 real failures, so about 2 in 3 flagged machines really failed.

Random Forest catches about 5 in 6 failures with far fewer false alarms than Logistic Regression. Rotational speed, tool wear, torque and the engineered power feature carry the most weight in the model.

## How to run

```bash
git clone https://github.com/RAJEEV-2812/Predictive-Maintenance-of-Mechanical-Using-Data-Analysis.git
cd Predictive-Maintenance-of-Mechanical-Using-Data-Analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook code.ipynb
```

Place `Predictive Maintenance Dataset.csv` (the AI4I 2020 CSV) in the same folder as the notebook.

## Limitations and next steps

- The data is synthetic, so the results show the method rather than performance on a real production line.
- Tune the decision threshold to the real cost of a missed failure versus an unnecessary inspection.
- Try gradient boosting and predict the failure mode, not only whether a failure happens.

## Author

Rajeev · MSc Data Science, B.Tech Mechanical Engineering
[LinkedIn](https://www.linkedin.com/in/rajeev2812) · [GitHub](https://github.com/RAJEEV-2812)
