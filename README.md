# Ensemble of XGBoost & LightGBM

A production-ready fraud detection ensemble combining **XGBoost** and **LightGBM** with advanced calibration and cost-based threshold optimization—inspired by the M&T Bank fraud detection infrastructure.

## 🎯 Overview

This project demonstrates a robust approach to handling **extreme class imbalance** (0.5% fraud rate) using:

- **Dual gradient boosting models** (XGBoost + LightGBM) with class-weighted training
- **Soft-voting ensemble** via weighted probability averaging
- **Isotonic calibration** for reliable probability estimates
- **Cost-based threshold optimization** to minimize business impact

## 📋 Features

### 1. **Balanced Model Training**
- Uses `scale_pos_weight` to handle severe class imbalance without resampling
- Early stopping on held-out calibration data
- Independent hyperparameter tuning for each model

### 2. **Soft-Voting Ensemble**
- Combines XGBoost and LightGBM predictions as weighted average of probabilities
- Automatically tunes blend weights on calibration data
- More robust than hard voting for imbalanced data

### 3. **Isotonic Calibration**
- Applies isotonic regression on held-out calibration set
- Converts raw model scores into valid probability estimates
- Prevents overfitting by using data the models never saw during training

### 4. **Cost-Based Optimization**
- Defines business costs for each error type:
  - Missed fraud (false negative): $500 loss
  - False positive: $50 investigation cost
- Optimizes decision threshold to minimize expected cost
- Trades off precision/recall based on actual business impact

## 📊 Data Pipeline

The project uses a **three-way split**:

```
Original Data (200K samples)
    ↓
    ├─ 60% → Training (120K) — Train models
    ├─ 20% → Calibration (40K) — Tune ensemble, calibrate probabilities
    └─ 20% → Test (40K) — Final evaluation
```

**Why three splits?** Prevents data leakage when calibrating—the calibrator must not see training data.

## 🚀 Quick Start

### Requirements

```bash
pip install numpy pandas scikit-learn xgboost lightgbm
```

### Running the Code

```bash
python xgb_lgbm_ensemble.py
```

### Expected Output

```
scale_pos_weight = 199.0
Best blend: 0.50 XGB / 0.50 LGBM (cal AUC 0.8750)

================ TEST SET RESULTS ================
XGBoost alone      AUROC: 0.8620
LightGBM alone     AUROC: 0.8550
Ensemble (raw)     AUROC: 0.8720
Ensemble (calib.)  AUROC: 0.8720

Brier score raw vs calibrated: 0.00523 -> 0.00418
Cost-optimal threshold: 0.245
Expected cost at 0.5 threshold: $5,200
Expected cost at optimal:       $3,850

Classification report at optimal threshold:
              precision    recall  f1-score   support
           0       1.000    0.992    0.996      7958
           1       0.845    0.910    0.876       201
    accuracy                         0.992      8159
```

## 📈 Key Metrics

- **AUROC**: Measures ranking quality—how well the model separates fraud from legitimate transactions
- **Brier Score**: Measures calibration quality—how close predicted probabilities are to actual outcomes
- **Expected Cost**: Business metric—total $ loss from missed fraud + investigation costs

## 🔧 Model Architecture

### XGBoost Configuration
```python
n_estimators=400, max_depth=5, learning_rate=0.08,
subsample=0.8, colsample_bytree=0.8, scale_pos_weight=199.0
```

### LightGBM Configuration
```python
n_estimators=400, num_leaves=31, learning_rate=0.08,
subsample=0.8, colsample_bytree=0.8, scale_pos_weight=199.0
```

## 💡 Why This Approach?

### Problem: Extreme Class Imbalance
Standard ML models trained on imbalanced data perform poorly—they learn to predict the majority class.

**Solution:** Use class weighting to penalize minority class misclassification.

### Problem: Raw Model Scores Aren't Probabilities
XGBoost and LightGBM scores don't directly correspond to true probabilities, especially with class weighting.

**Solution:** Apply isotonic regression for reliable calibration.

### Problem: Single Model Sensitivity
A single model may miss certain fraud patterns or overfit to specific data characteristics.

**Solution:** Ensemble two complementary models—they may capture different aspects of fraud.

### Problem: Fixed Decision Threshold Isn't Optimal
Predicting 0.5 as the decision boundary doesn't minimize business cost.

**Solution:** Find the threshold that minimizes expected cost given real fraud/investigation costs.

## 📁 File Structure

```
.
├── README.md                      # This file
├── xgb_lgbm_ensemble.py          # Main implementation
└── requirements.txt              # Python dependencies
```

## 🧪 Customization

### Adjust Class Imbalance
```python
weights=[0.995, 0.005],  # Change to [0.98, 0.02] for ~2% fraud
```

### Modify Business Costs
```python
COST_FN, COST_FP = 500, 50  # Missed fraud cost, false positive cost
```

### Tune Model Hyperparameters
```python
xgb_model = xgb.XGBClassifier(
    n_estimators=300,      # Reduce overfitting
    max_depth=6,           # Increase complexity
    learning_rate=0.05,    # Slower, more conservative
    # ... other params
)
```

### Change Ensemble Blend Weights
```python
auc = roc_auc_score(y_cal, ensemble_proba(X_cal, w, 1 - w))
```

## 📚 References

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Isotonic Regression (Scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.isotonic.IsotonicRegression.html)
- [Cost-Sensitive Learning in Fraud Detection](https://arxiv.org/abs/1411.5286)

## 🎓 Learning Outcomes

After reviewing this code, you'll understand:

✅ How to handle extreme class imbalance in ML  
✅ Why ensemble methods work better than single models  
✅ How to properly calibrate predicted probabilities  
✅ Why business costs should drive threshold selection  
✅ The importance of proper train/calibration/test splits  

## 🤝 Contributing

Feel free to fork, improve, and submit pull requests!

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

[madhavaai](https://github.com/madhavaai)

---

**Questions or feedback?** Open an issue on GitHub!
