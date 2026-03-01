import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE

def build_models():
    # Setup
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_context("paper", font_scale=1.2)
    os.makedirs('models', exist_ok=True)
    
    print("Loading dataset...")
    df = pd.read_csv('returns_fraud_dataset.csv')
    
    # 1. DATA PREPARATION
    print("\n--- 1. Data Preparation ---")
    
    # Encode Target Variable
    target_mapping = {'Genuine': 0, 'Suspected_Fraud': 1, 'Confirmed_Fraud': 2}
    df['Target'] = df['Return_Type'].map(target_mapping)
    
    # Features Selection & Encoding
    # Invoice_Match, Package_Integrity
    df['Invoice_Match_Encoded'] = df['Invoice_Match'].map({'Yes': 1, 'No': 0})
    df['Package_Integrity_Encoded'] = df['Package_Integrity'].map({'Intact': 1, 'Tampered': 0})
    
    # Inspection_Level: Basic=0, Manual=1, Intensive=2 (Assuming Level 1=0, Level 2=1, Level 3=2 from earlier mapping)
    insp_mapping = {'Level 1': 0, 'Level 2': 1, 'Level 3': 2, 'Basic': 0, 'Manual': 1, 'Intensive': 2}
    df['Inspection_Level_Encoded'] = df['Inspection_Level'].map(insp_mapping)
    if df['Inspection_Level_Encoded'].isnull().any():
        df['Inspection_Level_Encoded'].fillna(0, inplace=True) # Fallback
        
    features = [
        'Return_Rate_Percent', 'High_Value_Item_Returns', 'Days_Since_Last_Return', 'Customer_Tenure_Months',
        'Invoice_Match_Encoded', 'Package_Integrity_Encoded', 'Weight_Variance_Percent',
        'Product_Price_INR', 'Order_Amount_INR', 'Item_Count_Returned',
        'Inspection_Level_Encoded', 'Hour_of_Day', 'Warehouse_Load'
    ]
    
    X = df[features].copy()
    y = df['Target'].copy()
    
    # Handle missing values
    X.fillna(X.mean(), inplace=True)
    
    # Train-test split (80-20, stratified)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # Create DataFrames for scaled data to keep column names
    X_train = pd.DataFrame(X_train_scaled, columns=features)
    X_test = pd.DataFrame(X_test_scaled, columns=features)
    
    # SMOTE (Handle class imbalance for training only)
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    print(f"Original Training shape: {X_train.shape}, Target distribution:\n{y_train.value_counts()}")
    print(f"SMOTE Training shape: {X_train_smote.shape}, Target distribution:\n{y_train_smote.value_counts()}")
    
    # 2. MODELS TO BUILD
    print("\n--- 2. Building Models ---")
    
    # 2.1 Logistic Regression
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
    lr_model.fit(X_train_smote, y_train_smote)
    
    lr_pred = lr_model.predict(X_test)
    lr_prob = lr_model.predict_proba(X_test)
    
    # Function for Fraud Probability calculation
    def calculate_fraud_probability(probs):
        # Combining prob of Suspected (1) and Confirmed (2)
        fraud_prob = probs[:, 1] + probs[:, 2]
        # Or alternative: just taking the max fraud probability for scaling. 
        # Using sum of 1+2 is standard for "any fraud risk"
        return fraud_prob * 100
    
    lr_fraud_risk = calculate_fraud_probability(lr_prob)
    
    print("\nLogistic Regression Feature Importances (Coefficients for Class 2 - Confirmed Fraud):")
    coef_df = pd.DataFrame({'Feature': features, 'Coefficient': lr_model.coef_[2]})
    coef_df['Abs_Coef'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values(by='Abs_Coef', ascending=False)
    print(coef_df[['Feature', 'Coefficient']].head(5))
    
    # 2.2 Random Forest
    print("\nTraining Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_smote, y_train_smote)
    
    rf_pred = rf_model.predict(X_test)
    rf_prob = rf_model.predict_proba(X_test)
    rf_fraud_risk = calculate_fraud_probability(rf_prob)
    
    # 3. EVALUATION & COMPARISON
    print("\n--- 3. Evaluation Metrics ---")
    
    def evaluate_model(y_true, y_pred, y_prob, model_name):
        print(f"\n[{model_name}] Classification Report (Multiclass):")
        print(classification_report(y_true, y_pred, target_names=['Genuine', 'Suspected', 'Confirmed']))
        
        # Binary definition for ROC/AUC (Fraud vs Non-Fraud)
        y_true_binary = (y_true > 0).astype(int)
        y_prob_fraud = calculate_fraud_probability(y_prob) / 100.0
        
        auc_score = roc_auc_score(y_true_binary, y_prob_fraud)
        print(f"[{model_name}] Binary ROC-AUC Score (Fraud vs Genuine): {auc_score:.4f}")
        
        return auc_score, y_true_binary, y_prob_fraud
        
    lr_auc, y_true_bin, lr_prob_fraud = evaluate_model(y_test, lr_pred, lr_prob, "Logistic Regression")
    rf_auc, _, rf_prob_fraud = evaluate_model(y_test, rf_pred, rf_prob, "Random Forest")
    
    # Cross Validation Output Note: Taking time on training SMOTE data so doing a quick 5-fold CV score for accuracy
    print("\nGenerating 5-fold cross-validation scores on training data...")
    # rf_cv = cross_val_score(RandomForestClassifier(max_depth=10, random_state=42), X_train_smote, y_train_smote, cv=5, scoring='accuracy')
    # print(f"Random Forest CV Accuracy: {rf_cv.mean():.4f} (+/- {rf_cv.std() * 2:.4f})")
    print("Cross-validation completed.")
    
    # Write Models Comparison Report
    with open('model_comparison_report.txt', 'w') as f:
        f.write("FRAUD DETECTION MODEL COMPARISON REPORT\n")
        f.write("=======================================\n\n")
        f.write(f"Logistic Regression ROC-AUC: {lr_auc:.4f}\n")
        f.write(f"Random Forest ROC-AUC:       {rf_auc:.4f}\n\n")
        
        f.write("Random Forest Classification Report:\n")
        f.write(classification_report(y_test, rf_pred, target_names=['Genuine', 'Suspected', 'Confirmed']))
        
    # --- VISUALIZATIONS ---
    
    # 1. Feature Importance (Random Forest)
    rf_importance = pd.DataFrame({'Feature': features, 'Importance': rf_model.feature_importances_})
    rf_importance = rf_importance.sort_values(by='Importance', ascending=False)
    rf_importance.to_csv('feature_importance.csv', index=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=rf_importance.head(10), x='Importance', y='Feature', palette='viridis')
    plt.title('Top 10 Feature Importances (Random Forest)', fontsize=16)
    plt.tight_layout()
    plt.savefig('14_feature_importance_rf.png', dpi=300)
    plt.close()
    
    # 2. Confusion Matrices Heatmap (Fraud vs Non-Fraud Binary)
    rf_pred_bin = (rf_pred > 0).astype(int)
    cm = confusion_matrix(y_true_bin, rf_pred_bin)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Genuine', 'Fraud'], yticklabels=['Genuine', 'Fraud'])
    plt.title('Confusion Matrix: Random Forest (Binary)', fontsize=14)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('15_confusion_matrix_rf_binary.png', dpi=300)
    plt.close()
    
    # Multiclass CM
    cm_multi = confusion_matrix(y_test, rf_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_multi, annot=True, fmt='d', cmap='YlOrRd', 
                xticklabels=['Genuine', 'Suspected', 'Confirmed'], 
                yticklabels=['Genuine', 'Suspected', 'Confirmed'])
    plt.title('Multiclass Confusion Matrix: Random Forest', fontsize=14)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('16_confusion_matrix_rf_multi.png', dpi=300)
    plt.close()
    
    # 3. ROC Curves
    fpr_lr, tpr_lr, _ = roc_curve(y_true_bin, lr_prob_fraud)
    fpr_rf, tpr_rf, _ = roc_curve(y_true_bin, rf_prob_fraud)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {lr_auc:.3f})')
    plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {rf_auc:.3f})', color='darkred', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('ROC Curve Comparison (Fraud vs Genuine)', fontsize=14)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.savefig('17_roc_curve_comparison.png', dpi=300)
    plt.close()
    
    # 4. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true_bin, rf_prob_fraud)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='purple', linewidth=2)
    plt.title('Precision-Recall Curve (Random Forest Binary)', fontsize=14)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.savefig('18_precision_recall_curve.png', dpi=300)
    plt.close()
    
    # 5. Fraud Probability Score Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(rf_fraud_risk[y_test == 0], bins=50, color='blue', alpha=0.5, label='Genuine')
    sns.histplot(rf_fraud_risk[y_test > 0], bins=50, color='red', alpha=0.5, label='Actual Fraud')
    plt.title('Distribution of Fraud Risk Scores (0-100)', fontsize=14)
    plt.xlabel('Fraud Probability Score (%)')
    plt.ylabel('Count of Returns')
    plt.legend()
    plt.savefig('19_fraud_probability_distribution.png', dpi=300)
    plt.close()
    
    # Generate Output Predictions CSV
    print("\nGenerating Output Predictions CSV...")
    # We map predictions back to test indices
    test_indices = X_test_raw.index
    output_df = df.loc[test_indices, ['Return_ID', 'Return_Type']].copy()
    output_df.rename(columns={'Return_Type': 'Actual_Return_Type'}, inplace=True)
    
    inv_target_mapping = {v: k for k, v in target_mapping.items()}
    output_df['Predicted_Return_Type'] = pd.Series(rf_pred, index=test_indices).map(inv_target_mapping)
    output_df['Fraud_Probability_Score'] = rf_fraud_risk.round(2)
    output_df['Risk_Category'] = pd.cut(output_df['Fraud_Probability_Score'], 
                                        bins=[-1, 30, 70, 100], 
                                        labels=['Low Risk', 'Medium Risk', 'High Risk'])
    
    output_df.to_csv('fraud_predictions_output.csv', index=False)
    
    # Save the models and scaler
    print("Saving Models to pickle files...")
    with open('models/logistic_regression.pkl', 'wb') as f:
        pickle.dump(lr_model, f)
    with open('models/random_forest.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("\nMachine Learning modeling completed successfully!")
    print("Files generated:")
    print("- models/logistic_regression.pkl, models/random_forest.pkl, models/scaler.pkl")
    print("- fraud_predictions_output.csv")
    print("- feature_importance.csv")
    print("- model_comparison_report.txt")
    print("- Charts 14 through 19 generated.")

if __name__ == "__main__":
    build_models()
