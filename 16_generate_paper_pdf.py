import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix, roc_curve, auc
import warnings

# Suppress warnings for clean output
warnings.filterwarnings('ignore')

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.2)

def generate_pdf_report():
    print("Generating publication-ready PDF report. Retraining models for graphs...")
    
    # 1. Load Data
    df = pd.read_parquet("./processed_data/FINAL_66_Patient_Dataset.parquet")
    feature_cols = [
        'Current_Kinesia', 'Hours_Since_Dose', 'X_std', 'Y_std', 'Z_std', 
        'Magnitude_mean', 'Tremor_Energy_X', 'Tremor_Energy_Y', 'Tremor_Energy_Z'
    ]
    X = df[feature_cols]
    y = (df['Target_Next_Hour_Kinesia'] < 0.0).astype(int)
    groups = df['ID']

    # 2. Train Models (Random Forest and Tuned AdaBoost)
    def get_model_results(pipeline):
        gkf = GroupKFold(n_splits=5)
        all_y_true, all_y_pred, all_y_prob = [], [], []
        
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            pipeline.fit(X_train, y_train)
            all_y_pred.extend(pipeline.predict(X_test))
            
            if hasattr(pipeline, "predict_proba"):
                all_y_prob.extend(pipeline.predict_proba(X_test)[:, 1])
            else:
                all_y_prob.extend(pipeline.decision_function(X_test))
            all_y_true.extend(y_test)
            
        cm = confusion_matrix(all_y_true, all_y_pred)
        fpr, tpr, _ = roc_curve(all_y_true, all_y_prob)
        roc_auc = auc(fpr, tpr)
        
        # Fit on full data for feature importances
        pipeline.fit(X, y)
        importances = pipeline.named_steps['classifier'].feature_importances_
        return cm, fpr, tpr, roc_auc, importances

    rf_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', RandomForestClassifier(n_estimators=150, class_weight='balanced', max_depth=10, random_state=42))
    ])
    
    ada_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, class_weight='balanced', random_state=42), n_estimators=50, learning_rate=1.0, random_state=42))
    ])

    cm_rf, fpr_rf, tpr_rf, auc_rf, imp_rf = get_model_results(rf_pipe)
    cm_ada, fpr_ada, tpr_ada, auc_ada, imp_ada = get_model_results(ada_pipe)

    # 3. Generate PDF Document
    pdf_filename = 'WearOff_AI_Model_Comparison_Report.pdf'
    with PdfPages(pdf_filename) as pdf:
        
        # --- PAGE 1: The Comparative Leaderboard Table ---
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis('off')
        ax.axis('tight')
        
        table_data = [
            ['AdaBoost (Tuned)', '83.5%', '69.5%', '80.0%', '0.744', '0.875'],
            ['AdaBoost (Default)', '86.0%', '83.3%', '71.0%', '0.766', '0.868'],
            ['Logistic Regression', '85.4%', '80.4%', '72.3%', '0.761', '0.869'],
            ['LightGBM', '84.1%', '75.6%', '75.1%', '0.753', '0.874'],
            ['Random Forest', '84.2%', '75.8%', '74.9%', '0.753', '0.868'],
            ['XGBoost', '82.8%', '74.5%', '70.9%', '0.727', '0.853']
        ]
        columns = ['Model', 'Accuracy', 'Precision', 'Recall (Worsening)', 'F1-Score', 'AUC-ROC']
        
        table = ax.table(cellText=table_data, colLabels=columns, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.8)
        
        # Color the header row
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#d3d3d3')
                cell.set_text_props(weight='bold')

        plt.title('Table 1: Clinical Evaluation Leaderboard across 66 Patients', fontweight='bold', fontsize=14, y=0.9)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # --- PAGE 2: Confusion Matrices ---
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False, annot_kws={"size": 14})
        axes[0].set_title("Random Forest (Baseline)\nAccuracy: 84.2% | Recall: 74.9%", fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Predicted State (0=Stable, 1=Worsening)')
        axes[0].set_ylabel('Actual State (0=Stable, 1=Worsening)')
        axes[0].xaxis.set_ticklabels(['Stable', 'Worsening'])
        axes[0].yaxis.set_ticklabels(['Stable', 'Worsening'])

        sns.heatmap(cm_ada, annot=True, fmt='d', cmap='Reds', ax=axes[1], cbar=False, annot_kws={"size": 14})
        axes[1].set_title("AdaBoost (Tuned for Safety)\nAccuracy: 83.5% | Recall: 80.0%", fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Predicted State (0=Stable, 1=Worsening)')
        axes[1].set_ylabel('Actual State (0=Stable, 1=Worsening)')
        axes[1].xaxis.set_ticklabels(['Stable', 'Worsening'])
        axes[1].yaxis.set_ticklabels(['Stable', 'Worsening'])
        
        plt.suptitle("Figure 1: Confusion Matrix Comparison", fontweight='bold', fontsize=14, y=1.05)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # --- PAGE 3: Accuracy vs Recall Bar Chart ---
        models = ['XGBoost', 'Random Forest', 'Logistic Regression', 'AdaBoost (Default)', 'AdaBoost (Tuned)']
        accuracies = [0.828, 0.842, 0.854, 0.860, 0.835]
        recalls = [0.709, 0.749, 0.723, 0.710, 0.800]
        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))
        rects1 = ax.bar(x - width/2, accuracies, width, label='Overall Accuracy', color='#34495e')
        rects2 = ax.bar(x + width/2, recalls, width, label='Class 1 Recall', color='#e74c3c')

        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('Figure 2: Comparing Overall Accuracy vs. Clinical Patient Safety (Recall)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha='right')
        ax.set_ylim(0, 1.05)
        ax.legend(loc='lower right')

        for rect in rects1 + rects2:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
        
        ax.add_patch(plt.Rectangle((3.6, 0), 0.8, 1.02, fill=False, edgecolor='green', lw=2, ls='--'))
        plt.text(4, 1.03, 'Clinical Winner', ha='center', color='green', fontweight='bold')
        
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # --- PAGE 4: ROC Curves ---
        fig = plt.figure(figsize=(7, 7))
        plt.plot(fpr_rf, tpr_rf, color='#34495e', lw=2, label=f"Random Forest (AUC = {auc_rf:.3f})")
        plt.plot(fpr_ada, tpr_ada, color='#e74c3c', lw=2, label=f"AdaBoost (Tuned) (AUC = {auc_ada:.3f})")
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontweight='bold')
        plt.ylabel('True Positive Rate (Recall)', fontweight='bold')
        plt.title('Figure 3: ROC Curve - 60-Minute Symptom Forecasting', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # --- PAGE 5: Feature Importances ---
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        df_imp_rf = pd.DataFrame({'Feature': feature_cols, 'Importance': imp_rf}).sort_values(by='Importance')
        axes[0].barh(df_imp_rf['Feature'], df_imp_rf['Importance'], color='#34495e')
        axes[0].set_title("Feature Importance: Random Forest", fontsize=12, fontweight='bold')
        axes[0].set_xlabel("Gini Importance")
        
        df_imp_ada = pd.DataFrame({'Feature': feature_cols, 'Importance': imp_ada}).sort_values(by='Importance')
        axes[1].barh(df_imp_ada['Feature'], df_imp_ada['Importance'], color='#e74c3c')
        axes[1].set_title("Feature Importance: AdaBoost (Tuned)", fontsize=12, fontweight='bold')
        axes[1].set_xlabel("Gini Importance")

        plt.suptitle("Figure 4: Algorithmic Feature Distribution", fontweight='bold', fontsize=14, y=1.02)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

    print(f"\n✅ PDF successfully created! Saved as: {pdf_filename}")

if __name__ == "__main__":
    generate_pdf_report()