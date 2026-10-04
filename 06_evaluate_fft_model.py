import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

def train_fft_model():
    print("=== Training Forecasting Model (With FFT Tremor Energy) ===\n")
    df = pd.read_parquet("./processed_data/final_ML_FFT_dataset.parquet")
    
    # Feature set combining temporal history, raw variance, medication, and FFT spectral power
    feature_cols = ['Current_Kinesia', 'Hours_Since_Dose', 'X_std', 'Tremor_Energy_X']
    X = df[feature_cols]
    y = (df['Target_Next_Hour_Kinesia'] < 0.0).astype(int)
    groups = df['ID']
    
    gkf = GroupKFold(n_splits=5)
    fold_accuracies = []
    all_y_true = []
    all_y_pred = []
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        fold_accuracies.append(accuracy_score(y_test, y_pred))
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
    print(f"Average Patient-Disjoint Accuracy: {np.mean(fold_accuracies):.2f}")
    print("\nClassification Report (0 = Normal, 1 = Worsening Next Hour):")
    print(classification_report(all_y_true, all_y_pred))
    
    print("\nFeature Importances:")
    for name, importance in zip(feature_cols, clf.feature_importances_):
        print(f"{name}: {importance:.3f}")

if __name__ == "__main__":
    train_fft_model()