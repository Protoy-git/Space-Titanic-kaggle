# Spaceship Titanic — Passenger Transport Prediction

A binary classification machine learning project built on the [Kaggle Spaceship Titanic dataset](https://www.kaggle.com/competitions/spaceship-titanic) to predict whether a passenger was transported to an alternate dimension during the spaceship's collision with a spacetime anomaly.

## Project Workflow & Pipeline

To prevent data leakage between training and validation splits, all preprocessing steps were encapsulated inside a Scikit-Learn `Pipeline` and `ColumnTransformer`:

1. **Train-Validation Split:** Split the labeled dataset 80/20 (`random_state=42`) prior to any imputation or encoding.
2. **Encoding & Scaling:**
   * Applied `RareLabelEncoder` (`tol=0.05`, `n_categories=3`) followed by `OneHotEncoder(handle_unknown="ignore")` for categorical variables.
   * Applied `StandardScaler` to numerical features.
3. **Model Selection & Hyperparameter Tuning:**
   * Evaluated three tree-based and ensemble classifiers—**Decision Tree**, **Random Forest**, and **XGBoost**—using 5-fold cross-validation (`RandomizedSearchCV`).
   * Performed a focused `GridSearchCV` on the top-performing model (`RandomForestClassifier`) to finalize hyperparameters.

## Model Results

### 5-Fold Cross-Validation (`RandomizedSearchCV`)
| Model | Best CV Accuracy | Key Hyperparameters |
| :--- | :---: | :--- |
| **Random Forest** | **80.03%** | `n_estimators=500`, `min_samples_leaf=5` |
| **XGBoost** | 79.64% | `n_estimators=100`, `max_depth=3` |
| **Decision Tree** | 78.46% | `max_depth=9`, `min_samples_leaf=20` |

### Final Tuned Model (`GridSearchCV` — Random Forest)
* **Best Parameters:** `n_estimators=400`, `min_samples_leaf=10`, `max_features='sqrt'`, `max_depth=None`
* **5-Fold CV Accuracy:** **80.34%**
* **Hold-Out Validation Accuracy:** **79.24%** (Precision: `0.78`, Recall: `0.82`, F1-Score: `0.80` for transported passengers)
* **Top Predictive Features:** `Spa`, `RoomService`, `VRDeck`, `FoodCourt`, and `CryoSleep` status[cite: 1].

## Lessons Learned & Experimental Findings

* **Baseline Raw Features vs. Feature Engineering:** Prior to the final pipeline, multiple feature engineering and transformation experiments were tested (including extracting new features, domain-based imputation, and skewness adjustments), which reduced average accuracy across all three models to ~75%. Keeping the original feature set with minimal preprocessing preserved the signal in the raw spending features and yielded ~79–80% accuracy.
* **High-Cardinality Encoding Behavior:** Passing high-cardinality columns (`Cabin`, `Name`, `PassengerId`) through `RareLabelEncoder` collapsed them into single `Rare_var` columns rather than creating noisy, high-cardinality splits that hurt tree generalization.
* **Leak-Free Preprocessing:** Wrapping `SimpleImputer`, `RareLabelEncoder`, `OneHotEncoder`, and `StandardScaler` inside `ColumnTransformer` ensured consistent transformations across training folds, hold-out validation data, and the final Kaggle `test.csv`.

## Repository Structure

```text
├── Space_Titanic.ipynb       # Full Colab notebook with preprocessing, tuning, and evaluation
├── submission.csv            # Final Kaggle test set predictions
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation and findings
