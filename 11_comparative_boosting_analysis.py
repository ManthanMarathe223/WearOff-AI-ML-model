import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Suppress minor warnings for clean output
warnings.filterwarnings('ignore')

def run_model_comparison():
    print("=== Model Benchmarking: Patient-Disjoint Cross-Validation ===\n")
    
    # 1. Load data
    df = pd.read_parquet("./processed_data/FINAL_66_Patient_Dataset.parquet")
    
    feature_cols = [
        'Current_Kinesia', 'Hours_Since_Dose', 
        'X_std', 'Y_std', 'Z_std', 'Magnitude_mean',
        'Tremor_Energy_X', 'Tremor_Energy_Y', 'Tremor_Energy_Z'
    ]
    
    X = df[feature_cols]
    y = (df['Target_Next_Hour_Kinesia'] < 0.0).astype(int)
    groups = df['ID']
    
    # Calculate imbalance ratio for XGBoost (Negative Class / Positive Class)
    scale_pos = (y == 0).sum() / (y == 1).sum()
    
    # 2. Define the Model Arsenal
    models = {
        "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight='balanced', max_depth=10, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "LightGBM": LGBMClassifier(class_weight='balanced', random_state=42, n_estimators=150, max_depth=5, verbose=-1),
        "XGBoost": XGBClassifier(scale_pos_weight=scale_pos, random_state=42, n_estimators=150, max_depth=5, eval_metric='logloss')
    }
    
    results = []
    
    # 3. Benchmark Loop
    for name, clf in models.items():
        print(f"Training {name}...")
        gkf = GroupKFold(n_splits=5)
        
        all_y_true = []
        all_y_pred = []
        all_y_prob = []
        
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # IMPUTE NANS TO PREVENT CRASHES
            imputer = SimpleImputer(strategy='median')
            X_train_imp = imputer.fit_transform(X_train)
            X_test_imp = imputer.transform(X_test)
            
            clf.fit(X_train_imp, y_train)
            
            all_y_pred.extend(clf.predict(X_test_imp))
            
            if hasattr(clf, "predict_proba"):
                all_y_prob.extend(clf.predict_proba(X_test_imp)[:, 1])
            else:
                all_y_prob.extend(clf.decision_function(X_test_imp))
                
            all_y_true.extend(y_test)
            
        # Calculate Metrics
        acc = accuracy_score(all_y_true, all_y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(all_y_true, all_y_pred, average='binary')
        auc = roc_auc_score(all_y_true, all_y_prob)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": precision,
            "Recall (Worsening)": recall,
            "F1-Score": f1,
            "AUC-ROC": auc
        })
        
    # 4. Display Leaderboard
    print("\n=== Final Benchmark Leaderboard ===")
    results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

if __name__ == "__main__":
    run_model_comparison()