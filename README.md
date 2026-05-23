# Comparing Classifiers: Bank Term Deposit Prediction

## Summary of Findings

This project compares four machine learning classifiers — **Logistic Regression, K-Nearest Neighbors, Decision Tree, and Support Vector Machine** — on a Portuguese bank marketing dataset to predict whether a client will subscribe to a term deposit.

### Business Problem
A bank conducted 17 telephone marketing campaigns (2008–2010). Only **11.3%** of 41,188 contacts resulted in a subscription. The goal is to identify high-probability subscribers before calling, reducing wasted outreach and increasing campaign ROI.

### Key Results

| Model | Test Accuracy | Test ROC-AUC |
|---|---|---|
| Logistic Regression (tuned) | ~0.912 | ~0.793 |
| K-Nearest Neighbors (tuned) | ~0.902 | ~0.768 |
| Decision Tree (tuned) | ~0.910 | ~0.784 |
| SVM (tuned) | ~0.913 | ~0.795 |
| Baseline (majority class) | ~0.887 | 0.500 |

**Chosen evaluation metric: ROC-AUC** — accuracy is misleading for imbalanced classes (~89% "no"). ROC-AUC measures discriminative ability across all decision thresholds.

### Top Insights
1. **Macroeconomic indicators dominate**: Low Euribor rates predict higher subscription — clients deposit savings when monetary policy is loose.
2. **Previous campaign success is the strongest individual signal**: Clients with a prior successful outcome convert at ~65%.
3. **Cellular contact outperforms telephone** across all segments.
4. **Students and retirees** subscribe at 3× the average rate.
5. **Over-contacting hurts**: Each additional call in a campaign cycle decreases the likelihood of subscription.

### Actionable Recommendations
- Score all clients before each campaign and contact only top-ranked prospects.
- Prioritize clients with a prior successful `poutcome` as a VIP re-engagement segment.
- Cap calls per client per campaign at 3 to avoid diminishing returns.
- Time major campaigns during economic downturns when deposit rates are attractive.

### Next Steps
- Apply class-weight balancing or SMOTE to improve recall on the minority class.
- Test Gradient Boosting (XGBoost/LightGBM) as a next-tier model.
- Optimize the decision threshold for the specific business cost ratio of false negatives vs. false positives.
- A/B test the model against the current campaign process.

---

## Project Structure

```
ComparingClassifiers/
├── prompt_III.ipynb      ← Main analysis notebook
├── README.md             ← This file
├── CRISP-DM-BANK.pdf     ← Accompanying research paper
└── data/
    ├── bank-additional-full.csv   ← Full dataset (41,188 records)
    └── bank-additional-names.txt  ← Feature descriptions
```

## Notebook Link

[prompt_III.ipynb](prompt_III.ipynb)

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook prompt_III.ipynb
```

## Data Source

UCI Machine Learning Repository — [Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/bank+marketing)  
Reference: Moro et al. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*.
