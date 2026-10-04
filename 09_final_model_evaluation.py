import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

def run_final_evaluation():
    print("=== FINAL EVALUATION: 66-Patient Forecasting Model ===\n")
    
    # 1. Load the definitive dataset
    df = pd.read_parquet("./processed_data/FINAL_66_Patient_Dataset.parquet")
    
    # 2. Define the complete feature arsenal
    feature_cols = [
        'Current_Kinesia', 
        'Hours_Since_Dose', 
        'X_std', 'Y_std', 'Z_std', 
        'Magnitude_mean',
        'Tremor_Energy_X', 'Tremor_Energy_Y', 'Tremor_Energy_Z'
    ]
    
    X = df[feature_cols]
    
    # Target: Predicting if the patient will be in an OFF/worsened state (< 0.0) next hour
    y = (df['Target_Next_Hour_Kinesia'] < 0.0).astype(int)
    groups = df['ID']
    
    # 3. Strict Patient-Disjoint Cross Validation (5 folds)
    gkf = GroupKFold(n_splits=5)
    
    fold_accuracies = []
    all_y_true = []
    all_y_pred = []
    
    print("Evaluating folds across all 66 patients...")
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Using class_weight='balanced' to handle the natural imbalance of medical data
        clf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced', max_depth=10)
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        
        fold_acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(fold_acc)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
    print("\n=== Final Research Results ===")
    print(f"Total Predictive Windows: {len(df)}")
    print(f"Average Patient-Disjoint Accuracy: {np.mean(fold_accuracies):.3f}")
    
    print("\nClassification Report (0 = Normal, 1 = Worsening Next Hour):")
    print(classification_report(all_y_true, all_y_pred))
    
    print("\nFeature Importances:")
    importances = list(zip(feature_cols, clf.feature_importances_))
    # Sort by importance descending
    importances.sort(key=lambda x: x[1], reverse=True)
    for name, importance in importances:
        print(f"{name}: {importance:.3f}")

if __name__ == "__main__":
    run_final_evaluation()