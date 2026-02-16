# Class Imbalance Strategy - PIPI Detection

**Date:** January 27, 2026
**Project:** bp ML Engineer Interview - SageMaker MLOps Pipeline
**Dataset:** Hydraulic Fracturing Pressure Events (bpx pads)

## Executive Summary

**Final Dataset:** 688,202 samples with 2.23% positive class (PIPI events)
**Strategy:** Class weighting + recall-focused evaluation
**Expected Performance:** 70-80% recall, 65-75% precision
**Rationale:** Start with high-quality data (V1), scale with automated retraining (V2)

## Dataset Composition

### Selected Pads (V1 - MVP)

**Top 4 Pads by Class Balance:**

1. **SoniaR6WP**

   - Total samples: 193,387
   - Positive (PIPI): 6,095
   - Positive rate: **3.15%** ⭐ Best balance
   - Missing values: ~4,500-8,000 in key columns
   - Quality: Good
2. **BSMC3WP**

   - Total samples: 252,470
   - Positive (PIPI): 5,230
   - Positive rate: **2.07%**
   - Missing values: ~130-430 in key columns
   - Quality: Excellent
3. **Geffert**

   - Total samples: 70,818
   - Positive (PIPI): 1,302
   - Positive rate: **1.84%**
   - Missing values: ~50-60 in key columns
   - Quality: Excellent
4. **Gourley1H-6H**

   - Total samples: 171,527
   - Positive (PIPI): 2,746
   - Positive rate: **1.60%**
   - Missing values: ~7,600-22,000 in key columns
   - Quality: Moderate (needs more imputation)

### Combined Dataset (V1)

**Total Statistics:**

- **Total samples:** 688,202
- **Positive samples (PIPI):** 15,373
- **Negative samples (No event):** 672,829
- **Positive class rate:** 2.23%
- **Imbalance ratio:** 1:43.7 (positive:negative)

**Class Distribution:**

```
Label 0 (No Event):  672,829 (97.77%)
Label 1 (PIPI Event): 15,373 (2.23%)
```

## Excluded Pads (V2 Candidates)

**Pads excluded from V1 due to severe imbalance or data quality issues:**

1. **StateKateOlson**

   - Total samples: 171,304
   - Positive: 0
   - Positive rate: **0.00%**
   - Status: ❌ **UNUSABLE** (no events detected)
2. **Gentry5WP**

   - Total samples: 279,046
   - Positive: 438
   - Positive rate: **0.16%**
   - Status: ⚠️ Too imbalanced for V1, requires SMOTE
3. **StateLeeWay57**

   - Total samples: 123,114
   - Positive: 1,081
   - Positive rate: **0.88%**
   - Missing values: ~53,000 in key columns (43% missing!)
   - Status: ⚠️ Requires extensive imputation
4. **StateLeeWayI1**

   - Total samples: 209,963
   - Positive: 1,329
   - Positive rate: **0.63%**
   - Missing values: ~86,000-89,000 in key columns (42% missing!)
   - Status: ⚠️ Requires extensive imputation

**Potential V2 Addition:**

- Gentry5WP, StateLeeWay57, StateLeeWayI1 (after cleaning)
- Additional samples: +612,123
- Additional positives: +2,848
- Would bring total positive rate to ~1.40%

## Imbalance Assessment

### Severity Level: **Moderate**

**Classification:**

- Severe imbalance: <0.5% positive class
- Moderate imbalance: 0.5% - 5% positive class ✅ (2.23%)
- Mild imbalance: 5% - 20% positive class
- Balanced: >20% positive class

### Why 2.23% is Workable:

✅ **Sufficient positive samples:** 15,373 events (industry standard: >1,000 per class)
✅ **Standard techniques effective:** Class weighting handles 1:50 ratios well
✅ **Real-world comparable:** Credit card fraud (0.1-0.5%), medical diagnosis (1-5%)
✅ **Domain appropriate:** Anomaly detection typically has 1-5% positive rate

## Strategy

### 1. Class Weighting (Primary Approach)

**Implementation:**

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    class_weight='balanced',  # Automatically weights classes
    random_state=42
)
```

**How it works:**

- Automatically calculates: `weight = n_samples / (n_classes * class_count)`
- Class 0 weight: 688,202 / (2 × 672,829) = 0.51
- Class 1 weight: 688,202 / (2 × 15,373) = 22.38
- **Effect:** Misclassifying a PIPI event costs 44x more than a false alarm

**Why this approach:**

- ✅ No data duplication (SMOTE can create unrealistic samples)
- ✅ Preserves original distribution
- ✅ Works well with tree-based models
- ✅ Industry best practice for 1:50 imbalance

---

### 2. Evaluation Metrics (Recall-Focused)

**Primary Metric: Recall (Sensitivity)**

- **Target:** >75%
- **Why:** Missing a real PIPI event in production = potential equipment damage
- **Formula:** TP / (TP + FN)

**Secondary Metric: Precision**

- **Target:** >70%
- **Why:** Too many false alarms reduce operator trust
- **Formula:** TP / (TP + FP)

**Tertiary Metric: F1 Score**

- **Target:** >0.72
- **Why:** Harmonic mean balances precision/recall
- **Formula:** 2 × (Precision × Recall) / (Precision + Recall)

**NOT Using: Accuracy**

- ❌ Misleading for imbalanced data
- ❌ Model predicting all "No Event" gets 97.77% accuracy but 0% recall
- ❌ Not appropriate for safety-critical applications

**Confusion Matrix Focus:**

```
                  Predicted
                  0      1
Actual  0      TN     FP
        1      FN     TP  ← Minimize FN (missed events)
```

**Business Logic:**

- **False Negative (FN):** Missed PIPI event = HIGH COST (equipment risk)
- **False Positive (FP):** False alarm = LOW COST (operator checks, no harm)
- **Therefore:** Optimize for recall, accept moderate precision

---

### 3. Train/Validation Split Strategy

**Approach: Chronological Time-Based Split**

**Split Method:**

- First 80% chronologically → **Training** (550,562 samples)
- Last 20% chronologically → **Validation** (137,640 samples)

**Why NOT Random Split:**

```python
# ❌ BAD - Random split causes data leakage
X_train, X_val = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ GOOD - Chronological split
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]  # Earlier data
val_df = df.iloc[split_idx:]    # Later data
```

**Rationale:**

- ✅ Preserves temporal dependencies in time-series data
- ✅ Simulates production deployment (always predicting future)
- ✅ Prevents data leakage (future data influencing past predictions)
- ✅ More realistic performance estimate

**Alternative Considered:**

- Split by stage number (stages 1-12 train, 13+ validation)
- Pros: Natural operational boundaries
- Cons: Uneven class distribution across stages
- **Decision:** Use chronological for consistency

---

### 4. Fallback Options (If Performance < Targets)

**If Recall < 70% after initial training:**

**Option A: SMOTE (Synthetic Minority Oversampling)**

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(sampling_strategy=0.05, random_state=42)  # Upsample to 5%
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
```

- Pros: More positive samples for training
- Cons: Synthetic data may not represent real patterns
- When: If class weights alone insufficient

**Option B: Adjust Decision Threshold**

```python
# Default threshold: 0.5
# Lower threshold = higher recall, lower precision
y_pred = (model.predict_proba(X)[:, 1] > 0.3).astype(int)
```

- Pros: Quick tuning without retraining
- Cons: Precision drops significantly
- When: Need to boost recall by 5-10%

**Option C: Try XGBoost**

```python
import xgboost as xgb

model = xgb.XGBClassifier(
    scale_pos_weight=43.7,  # Ratio of negative to positive
    max_depth=6,
    learning_rate=0.1
)
```

- Pros: Often handles imbalance better than Random Forest
- Cons: Slower training, more hyperparameters
- When: Random Forest plateaus at 60-70% recall

**Option D: Focal Loss (Advanced)**

- Focuses training on hard-to-classify examples
- Requires custom implementation
- Reserve for V2 if needed

---

## Expected Performance

### Baseline Expectations (With Class Weighting)

**Conservative Estimate:**

- Recall: 70-75%
- Precision: 65-70%
- F1 Score: 0.67-0.72

**Optimistic Estimate:**

- Recall: 75-80%
- Precision: 70-75%
- F1 Score: 0.72-0.77

**Depends On:**

- Feature quality (rolling stats, deltas provide signal)
- Model choice (Random Forest vs XGBoost)
- Hyperparameter tuning effort

### Real-World Comparison

**Similar Production Systems:**

- Credit card fraud detection: 0.1% fraud, achieves 70-80% recall
- Medical diagnosis (rare disease): 1-3% positive, achieves 65-85% recall
- Network intrusion detection: 0.5-2% attacks, achieves 75-85% recall

**Our case (2.23% positive) is MORE balanced than these examples.**

## V2 Enhancement Plan

### Phase 2: Add More Data

**After V1 Validation:**

1. Clean excluded pads (imputation for high missing values)
2. Apply SMOTE to Gentry5WP (0.16% → ~2% through upsampling)
3. Upload cleaned data to S3 `data/processed/new/`
4. Lambda detects new data → triggers SageMaker retraining automatically
5. Model V2 trains on larger dataset (688K + 612K = 1.3M samples)
6. Compare V2 vs V1 performance in model registry
7. Deploy V2 if metrics improve

**Expected V2 Improvements:**

- Recall: +5-10% (more diverse training examples)
- Robustness: Better generalization across operational conditions
- Edge cases: Better handling of rare PIPI subtypes

### Phase 3: Multi-Class Classification (Future)

**Current:** Binary (PIPI yes/no)
**Future:** Multi-class (no event / minimal PIPI / actual PIPI)

**Enables:**

- Severity-based alerting (actual PIPI = urgent, minimal = monitor)
- More nuanced operational responses
- Better alignment with engineer mental model

**Requirements:**

- More training data (especially actual PIPI examples)
- Hierarchical model possible (detect → classify)
