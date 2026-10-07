import pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings

# Suppress warnings for clean output
warnings.filterwarnings('ignore')

def tune_adaboost():
    print("=== Hyperparameter Tuning: AdaBoost (Targeting Recall) ===\n")
    
    # 1. Load Data
    df = pd.read_parquet("./processed_data/FINAL_66_Patient_Dataset.parquet")
    
    feature_cols = [
        'Current_Kinesia', 'Hours_Since_Dose', 
        'X_std', 'Y_std', 'Z_std', 'Magnitude_mean',
        'Tremor_Energy_X', 'Tremor_Energy_Y', 'Tremor_Energy_Z'
    ]
    
    X = df[feature_cols]
    y = (df['Target_Next_Hour_Kinesia'] < 0.0).astype(int)
    groups = df['ID']
    
    # 2. Build the Pipeline (Imputation -> Classification)
    # Using DecisionTreeClassifier to pass class_weight='balanced' directly to the AdaBoost stumps
    base_tree = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('adaboost', AdaBoostClassifier(estimator=base_tree, random_state=42))
    ])
    
    # 3. Define the Grid Search Space
    # prefix 'adaboost__' routes parameters to the classifier, 'adaboost__estimator__' routes to the base tree
    param_grid = {
        'adaboost__n_estimators': [50, 100, 200],
        'adaboost__learning_rate': [0.01, 0.1, 0.5, 1.0],
        'adaboost__estimator__max_depth': [1, 2] # Testing stumps vs slightly deeper trees
    }
    
    # 4. Strict Patient-Disjoint Cross Validation
    gkf = GroupKFold(n_splits=5)
    
    # We prioritize 'recall' to catch as many OFF states as possible
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=gkf,
        scoring=['recall', 'f1', 'accuracy'],
        refit='recall', # The metric used to select the best model
        n_jobs=-1,
        verbose=1
    )
    
    # 5. Execute Search
    print("Executing Grid Search across 66 patients (This may take a minute)...\n")
    grid_search.fit(X, y, groups=groups)
    
    # 6. Display Results
    print("=== Tuning Complete ===")
    print(f"Best Parameters Found for Maximizing Recall:")
    for param, value in grid_search.best_params_.items():
        # Clean up the prefix for readability
        clean_param = param.replace('adaboost__', '').replace('estimator__', 'base_')
        print(f"  - {clean_param}: {value}")
        
    print("\nBest Model Cross-Validated Metrics:")
    best_idx = grid_search.best_index_
    cv_results = grid_search.cv_results_
    
    print(f"  - Recall (Worsening): {cv_results['mean_test_recall'][best_idx]:.3f}")
    print(f"  - F1-Score: {cv_results['mean_test_f1'][best_idx]:.3f}")
    print(f"  - Accuracy: {cv_results['mean_test_accuracy'][best_idx]:.3f}")

if __name__ == "__main__":
    tune_adaboost()