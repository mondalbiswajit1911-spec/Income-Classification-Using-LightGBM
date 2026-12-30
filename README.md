# Income Classification Using LightGBM

Predict whether an individual's annual income exceeds $50K using the U.S. Census "Adult" dataset, via LightGBM.

## Dataset
- Source: `data.csv` (Adult census data)
- Rows: 32,561; Columns: 14
- Target: `Income` — `<=50K` (class 0) vs `>50K` (class 1)
- Class distribution: 24,720 (<=50K) vs 7,841 (>50K) — imbalanced (~3.15:1)
- Missing values (`?`): Workclass 1,836; Occupation 1,843; Country 583

## Features
Age, Workclass, fnlwgt, Education, Education-Num, Marital Status, Occupation, Relationship, Sex, Capital Gain, Capital Loss, Hours per week, Country.

## Approach
1. Replace `?` with NaN and drop rows with missing values → 24,129 training / 6,033 test rows .
2. Label-encode categorical columns.
3. Stratified 80/20 train/test split (random_state=42).
4. Train `LGBMClassifier` (500 estimators, lr=0.05, early stopping 50 rounds) → best iteration 179.

## Results
- **Accuracy: 0.8686**
- **ROC-AUC: 0.9247**
- Class 0 (<=50K): precision 0.89, recall 0.94, f1 0.91 (support 4,531)
- Class 1 (>50K): precision 0.78, recall 0.66, f1 0.71 (support 1,502)

Confusion matrix and feature-importance plot are in the notebook.

## Files
- `data.csv` — raw data
- `Income_Classification_LightGBM.ipynb` — full pipeline notebook
- `README.md` — this report

## Notes
- Class imbalance affects recall for the minority class (>50K); future work could apply class weights or resampling.
- Categorical encoding via LabelEncoder; tree-based model handles ordinal codes acceptably.
