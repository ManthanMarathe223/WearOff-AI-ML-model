import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

def train_baseline_model():
    print("=== Training Baseline Forecasting Model (Patient-Disjoint) ===\n")
    
    # 1. Load the pristine dataset Member 1 built
    df = pd.read_parquet("./processed_data/final_ML_forecasting_dataset.parquet")
    
    # 2. Define Features (X), Target (y), and Groups (Patient IDs)
    # We drop ID, Day, and Time because the model shouldn't learn from raw timestamps or names
    X = df[['X_std', 'Y_std', 'Z_std', 'Magnitude_mean', 'Current_Kinesia']]
    
    # For a baseline, let's simplify the target to a binary classification:
    # 0 = Normal/Good state (Score 0.0 or positive)
    # 1 = Worsening/OFF state (Score < 0.0)
    y = (df['Target_Next_Hour_Kinesia'] < 0.0).astype(int)
    
    groups = df['ID']
    
    # 3. Set up Patient-Disjoint Cross Validation (5 folds)
    # This guarantees that patients in the training set are NEVER in the test set
    gkf = GroupKFold(n_splits=5)
    
    fold_accuracies = []
    all_y_true = []
    all_y_pred = []
    
    print("Evaluating folds...")
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Train a robust baseline model
        clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        clf.fit(X_train, y_train)
        
        # Predict on the unseen patients
        y_pred = clf.predict(X_test)
        
        fold_acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(fold_acc)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
        # Print which patients were used for testing in this fold to prove no leakage
        test_patients = groups.iloc[test_idx].unique()
        print(f"Fold {fold+1}: Accuracy = {fold_acc:.2f} | Tested on unseen patients: {test_patients}")
        
    print("\n=== Final Cross-Validated Results ===")
    print(f"Average Patient-Disjoint Accuracy: {np.mean(fold_accuracies):.2f}")
    
    # Because our classes are imbalanced (most hours are normal), we look at Precision/Recall
    print("\nClassification Report (0 = Normal, 1 = Worsening Next Hour):")
    print(classification_report(all_y_true, all_y_pred))
    
    # Quick feature importance check
    print("\nFeature Importances:")
    for name, importance in zip(X.columns, clf.feature_importances_):
        print(f"{name}: {importance:.3f}")

if __name__ == "__main__":
    train_baseline_model()