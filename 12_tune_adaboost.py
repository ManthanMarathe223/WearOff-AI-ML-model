import pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
from micromlgen import port

warnings.filterwarnings('ignore')

def tune_random_forest():
    print("=== Hyperparameter Tuning: Random Forest (Targeting Recall) ===\n")
    
    df = pd.read_parquet("./processed_data/FINAL_66_Patient_Dataset.parquet")
    
    feature_cols = [
        'Current_Kinesia', 'Hours_Since_Dose', 
        'X_std', 'Y_std', 'Z_std', 'Magnitude_mean',
        'Tremor_Energy_X', 'Tremor_Energy_Y', 'Tremor_Energy_Z'
    ]
    
    X = df[feature_cols]
    y = (df['Target_Next_Hour_Kinesia'] < 0.0).astype(int)
    groups = df['ID']
    
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))
    ])
    
    # 3. Define the Constrained Grid Search Space (TinyML optimized)
    param_grid = {
    'rf__n_estimators': [10, 20, 30],       # Fewer trees
    'rf__max_depth': [3, 4],                # Shallower trees
    'rf__min_samples_split': [2, 5]
    }
    
    gkf = GroupKFold(n_splits=5)
    
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=gkf,
        scoring=['recall', 'f1', 'accuracy'],
        refit='recall',
        n_jobs=-1,
        verbose=1
    )
    
    print("Executing Grid Search across 66 patients (This may take a minute)...\n")
    grid_search.fit(X, y, groups=groups)
    
    print("=== Tuning Complete ===")
    print("Best Parameters Found for Maximizing Recall:")
    for param, value in grid_search.best_params_.items():
        clean_param = param.replace('rf__', '')
        print(f"  - {clean_param}: {value}")
        
    print("\nBest Model Cross-Validated Metrics:")
    best_idx = grid_search.best_index_
    cv_results = grid_search.cv_results_
    
    print(f"  - Recall (Worsening): {cv_results['mean_test_recall'][best_idx]:.3f}")
    print(f"  - F1-Score: {cv_results['mean_test_f1'][best_idx]:.3f}")
    print(f"  - Accuracy: {cv_results['mean_test_accuracy'][best_idx]:.3f}")

    print("\nExporting model to C++ using micromlgen...")
    best_rf_model = grid_search.best_estimator_.named_steps['rf']
    
    c_code = port(best_rf_model, classname="WearOffModel")
    
    with open("RandomForestModel.h", "w") as f:
        f.write(c_code)
        
    print("✅ RandomForestModel.h generated successfully!")

if __name__ == "__main__":
    tune_random_forest()