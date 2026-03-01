import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import statsmodels.api as sm
from statsmodels.formula.api import ols

def analyze_operational_impact():
    # Setup
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_context("paper", font_scale=1.2)
    
    print("Loading dataset...")
    df = pd.read_csv('returns_fraud_dataset.csv', parse_dates=['Return_Receipt_DateTime', 'QC_Start_DateTime', 'QC_Clearance_DateTime', 'Return_Date'])
    df['Processing_Time_Hours'] = (df['QC_Clearance_DateTime'] - df['Return_Receipt_DateTime']).dt.total_seconds() / 3600
    
    summary_text = []
    
    print("\n" + "="*50)
    print("1. STATISTICAL TESTS")
    print("="*50)
    
    # 1. Independent t-test
    print("\n--- 1. Independent T-Test ---")
    gen_time = df[df['Return_Type'] == 'Genuine']['Processing_Time_Hours'].dropna()
    fraud_time = df[df['Return_Type'] != 'Genuine']['Processing_Time_Hours'].dropna()
    
    t_stat, p_val = stats.ttest_ind(fraud_time, gen_time, equal_var=False)
    mean_diff = fraud_time.mean() - gen_time.mean()
    
    print(f"Comparison: Processing Time (Fraudulent vs Genuine)")
    print(f"t-statistic: {t_stat:.4f}")
    print(f"p-value: {p_val:.4e}")
    print(f"Mean Difference: {mean_diff:.2f} hours")
    if p_val < 0.05:
        print("Interpretation: The difference in processing time is statistically significant (p < 0.05). Fraudulent returns take significantly longer.")
        summary_text.append("T-Test: Fraudulent returns take significantly longer to process (p < 0.05).")
    
    # 2. One-way ANOVA
    print("\n--- 2. One-Way ANOVA (Processing Time by Category) ---")
    categories = df['Product_Category'].unique()
    cat_groups = [df[df['Product_Category'] == cat]['Processing_Time_Hours'].dropna() for cat in categories]
    f_stat, p_val_anova = stats.f_oneway(*cat_groups)
    
    print(f"F-statistic: {f_stat:.4f}")
    print(f"p-value: {p_val_anova:.4e}")
    
    if p_val_anova < 0.05:
        print("Interpretation: Processing time differs significantly across Product Categories.")
        print("\nPost-hoc Tukey Test:")
        tukey = pairwise_tukeyhsd(endog=df['Processing_Time_Hours'], groups=df['Product_Category'], alpha=0.05)
        print(tukey)
        summary_text.append("ANOVA: Processing time differs significantly across Product Categories (p < 0.05).")
    
    # 3. Chi-square test
    print("\n--- 3. Chi-Square Test (Category vs Return Type) ---")
    contingency = pd.crosstab(df['Product_Category'], df['Return_Type'])
    chi2, p_val_chi2, dof, expected = stats.chi2_contingency(contingency)
    print(f"Chi2 statistic: {chi2:.4f}")
    print(f"p-value: {p_val_chi2:.4e}")
    print("\nObserved Frequencies:")
    print(contingency)
    print("\nExpected Frequencies:")
    print(pd.DataFrame(expected, index=contingency.index, columns=contingency.columns).round(1))
    
    if p_val_chi2 < 0.05:
        print("\nInterpretation: There is a significant association between Product Category and Return Type.")
        fraud_ratio = df[df['Return_Type'] != 'Genuine'].groupby('Product_Category').size() / df.groupby('Product_Category').size()
        disprop_cat = fraud_ratio.idxmax()
        print(f"Category with most disproportionate fraud: {disprop_cat}")
        summary_text.append(f"Chi-Square: Significant association between category and fraud. {disprop_cat} has disproportionate fraud.")
        
    # 4. Correlation Analysis
    print("\n--- 4. Correlation Analysis ---")
    corr_cols = ['Return_Rate_Percent', 'High_Value_Item_Returns', 'Days_Since_Last_Return', 'Quality_Score', 'Fraud_Probability']
    corr_matrix = df[corr_cols].corr(method='pearson')
    print("Pearson Correlation Matrix:")
    print(corr_matrix.round(3))
    
    # Correlation Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.2f')
    plt.title('Correlation Analysis of Fraud Predictors', fontsize=14)
    plt.tight_layout()
    plt.savefig('08_correlation_heatmap.png', dpi=300)
    plt.close()
    
    strongest_predictor = corr_matrix['Fraud_Probability'].drop('Fraud_Probability').abs().idxmax()
    print(f"\nStrongest predictor of Fraud_Probability: {strongest_predictor}")
    summary_text.append(f"Correlation: {strongest_predictor} is the strongest linear predictor of Fraud Probability.")
    
    # 5. Warehouse Load Impact
    print("\n--- 5. Warehouse Load Impact ---")
    df['Load_Level'] = pd.qcut(df['Warehouse_Load'], q=3, labels=['Low', 'Medium', 'High'])
    
    # Two-way ANOVA (Load_Level and Return_Type)
    # Using statsmodels
    model = ols('Processing_Time_Hours ~ C(Load_Level) + C(Return_Type) + C(Load_Level):C(Return_Type)', data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print("ANOVA Table (Load Level & Return Type on Processing Time):")
    print(anova_table)
    
    high_load_time = df[df['Load_Level'] == 'High']['Processing_Time_Hours'].mean()
    low_load_time = df[df['Load_Level'] == 'Low']['Processing_Time_Hours'].mean()
    inc_pct = ((high_load_time - low_load_time) / low_load_time) * 100
    print(f"\nProcessing time increased by {inc_pct:.2f}% during High vs Low load.")
    summary_text.append(f"Warehouse Load: Average processing time increases by {inc_pct:.2f}% during High load periods.")
    
    print("\n" + "="*50)
    print("2. OPERATIONAL IMPACT QUANTIFICATION")
    print("="*50)
    
    # 1. & 2. Impact Summary Table
    total_days = (df['Return_Date'].max() - df['Return_Date'].min()).days + 1
    
    impact_stats = []
    for rtype in ['Genuine', 'Suspected_Fraud', 'Confirmed_Fraud']:
        sub_df = df[df['Return_Type'] == rtype]
        count = len(sub_df)
        avg_time = sub_df['Processing_Time_Hours'].mean()
        total_hours = sub_df['Processing_Time_Hours'].sum()
        daily_hours = total_hours / total_days
        daily_cost = daily_hours * 500  # ₹500/hour
        
        impact_stats.append({
            'Return_Type': rtype,
            'Count': count,
            'Avg Time (hrs)': avg_time,
            'Total Hours/Day': daily_hours,
            'Daily Cost (INR)': daily_cost
        })
        
    impact_df = pd.DataFrame(impact_stats).set_index('Return_Type')
    print("\n--- Impact Summary Table ---")
    print(impact_df.round(2))
    
    # Save to CSV
    impact_df.to_csv('impact_summary_table.csv')
    
    # 3. Bottleneck Analysis
    print("\n--- 3. Bottleneck Analysis ---")
    insp_stats = df.groupby('Inspection_Level')['Processing_Time_Hours'].mean()
    print("Average Processing Time by Inspection Level:")
    print(insp_stats)
    
    worst_level = insp_stats.idxmax()
    print(f"Inspection level causing most delays: {worst_level}")
    
    # Queue time approx (Actual - minimum assumed optimal time per level)
    # Assume minimum possible times: Level 1: 1 hr, Level 2: 4 hrs, Level 3: 6 hrs
    df['Min_Possible_Time'] = df['Inspection_Level'].map({'Level 1': 1.0, 'Level 2': 4.0, 'Level 3': 6.0})
    df['Queue_Time'] = df['Processing_Time_Hours'] - df['Min_Possible_Time']
    avg_queue = df.groupby('Inspection_Level')['Queue_Time'].mean()
    print("\nAverage Queue/Inefficiency Time by Inspection Level (Hours):")
    print(avg_queue)
    summary_text.append(f"Bottleneck: {worst_level} causes the most delays with highest average processing time.")
    
    # 4. ROI Analysis
    print("\n--- 4. ROI Analysis ---")
    # Cost of fraud detection = 500 * total hours spent on suspected + confirmed
    # Cost of fraud loss = value of fraudulent returns that were 'Approved'
    detection_cost = df[df['Return_Type'] != 'Genuine']['Processing_Time_Hours'].sum() * 500
    
    # Usually confirmed fraud shouldn't be approved, but let's check what was 'Approved'
    missed_fraud_val = df[(df['Return_Type'] != 'Genuine') & (df['Final_Decision'] == 'Approved')]['Product_Price_INR'].sum()
    
    print(f"Total Cost of Fraud Detection (Inspector time): INR {detection_cost:,.2f}")
    if missed_fraud_val > 0:
        print(f"Total Cost of Fraud Loss (Missed Fraud Value): INR {missed_fraud_val:,.2f}")
    else:
        # Simulate some missed fraud for ROI perspective if none existed - but dataset might have 0 approved confirmed fraud
        # So we can calculate the "Prevented" fraud value
        prevented_fraud_val = df[(df['Return_Type'] != 'Genuine') & (df['Final_Decision'] == 'Rejected')]['Product_Price_INR'].sum()
        print(f"Total Fraud Value Prevented: INR {prevented_fraud_val:,.2f}")
        
    summary_text.append(f"ROI: Total fraud detection resource cost was INR {detection_cost:,.2f}")
    
    print("\n" + "="*50)
    print("3. VISUALIZATIONS")
    print("="*50)
    
    # Bar chart: Average processing time by Return_Type (with error bars)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x='Return_Type', y='Processing_Time_Hours', capsize=.1, errorbar=('ci', 95))
    plt.title('Average Processing Time by Return Type', fontsize=16)
    plt.ylabel('Processing Time (Hours)')
    plt.savefig('09_processing_time_bar_error.png', dpi=300)
    plt.close()
    
    # Heatmap: Product_Category vs Return_Type (processing time)
    cat_rtype_time = df.pivot_table(index='Product_Category', columns='Return_Type', values='Processing_Time_Hours', aggfunc='mean')
    plt.figure(figsize=(10, 6))
    sns.heatmap(cat_rtype_time, annot=True, cmap='YlOrRd', fmt='.2f')
    plt.title('Processing Time Heatmap: Category vs Return Type', fontsize=16)
    plt.ylabel('Product Category')
    plt.xlabel('Return Type')
    plt.savefig('10_category_type_heatmap.png', dpi=300)
    plt.close()
    
    # Box plot: Processing time distribution by Warehouse_Load
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Load_Level', y='Processing_Time_Hours', order=['Low', 'Medium', 'High'])
    plt.title('Processing Time Distribution by Warehouse Load', fontsize=16)
    plt.xlabel('Warehouse Load Level')
    plt.ylabel('Processing Time (Hours)')
    plt.savefig('11_warehouse_load_boxplot.png', dpi=300)
    plt.close()
    
    # Line plot: Cumulative operational cost over time
    daily_stats = df.groupby('Return_Date')['Processing_Time_Hours'].sum().reset_index()
    daily_stats['Daily_Cost'] = daily_stats['Processing_Time_Hours'] * 500
    daily_stats['Cumulative_Cost'] = daily_stats['Daily_Cost'].cumsum()
    
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=daily_stats, x='Return_Date', y='Cumulative_Cost', color='darkred', linewidth=2)
    plt.title('Cumulative Operational Cost of Inspections', fontsize=16)
    plt.xlabel('Date')
    plt.ylabel('Cumulative Cost (INR)')
    plt.fill_between(daily_stats['Return_Date'], daily_stats['Cumulative_Cost'], alpha=0.1, color='red')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('12_cumulative_cost_line.png', dpi=300)
    plt.close()
    
    # Scatter plot with regression: Return_Rate_Percent vs Processing_Time
    plt.figure(figsize=(10, 6))
    # Sample down if too large, but 6000 is fine for regplot
    sns.regplot(data=df, x='Return_Rate_Percent', y='Processing_Time_Hours', scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
    plt.title('Return Rate Percent vs Processing Time', fontsize=16)
    plt.xlabel('Return Rate (%)')
    plt.ylabel('Processing Time (Hours)')
    plt.savefig('13_return_rate_vs_proc_time_scatter.png', dpi=300)
    plt.close()
    
    # Save Impact Summary to TXT
    with open('Impact_Summary.txt', 'w') as f:
        f.write("="*50 + "\n")
        f.write("OPERATIONAL IMPACT & STATISTICAL ANALYSIS SUMMARY\n")
        f.write("="*50 + "\n\n")
        
        f.write("--- KEY FINDINGS ---\n")
        for st in summary_text:
            f.write(f"- {st}\n")
            
        f.write("\n--- IMPACT METRICS ---\n")
        f.write(impact_df.round(2).to_string())
        
        f.write("\n\n--- BOTTLENECK INSIGHTS ---\n")
        f.write(f"- Most delays occur at {worst_level}.\n")
        f.write(f"- Resource cost for investigating suspected and confirmed fraud: INR {detection_cost:,.2f}\n")
        
    print("\nOperational Impact Analysis complete. All reports and charts generated!")

if __name__ == "__main__":
    analyze_operational_impact()
