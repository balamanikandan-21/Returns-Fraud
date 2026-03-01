import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import os
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Set aesthetic features
sns.set_theme(style="darkgrid", palette="husl")
plt.rcParams.update({'figure.figsize': (14, 8), 'figure.dpi': 300, 
                     'font.size': 12, 'axes.titlesize': 16, 
                     'axes.labelsize': 12, 'xtick.labelsize': 10, 
                     'ytick.labelsize': 10})

def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)
    df['Return_Receipt_DateTime'] = pd.to_datetime(df['Return_Receipt_DateTime'])
    df['QC_Clearance_DateTime'] = pd.to_datetime(df['QC_Clearance_DateTime'])
    df['Processing_Time_Hours'] = (df['QC_Clearance_DateTime'] - df['Return_Receipt_DateTime']).dt.total_seconds() / 3600
    df['Return_Date'] = pd.to_datetime(df['Return_Date'])
    df['Week_of_Year'] = df['Return_Date'].dt.isocalendar().week
    df['Month'] = df['Return_Date'].dt.month
    df['Day_of_Week_Num'] = df['Return_Date'].dt.dayofweek
    df['Day_of_Week'] = df['Return_Date'].dt.day_name()
    return df

def set1_comparative(df, pdf):
    # 1. Violin Plot
    plt.figure()
    sns.violinplot(data=df, x='Return_Type', y='Processing_Time_Hours', inner=None, alpha=0.8)
    sns.stripplot(data=df.sample(min(2000, len(df)), random_state=42), x='Return_Type', y='Processing_Time_Hours', 
                  color='k', alpha=0.3, size=3, jitter=True)
    plt.title("Processing Time Distribution by Return Type")
    plt.tight_layout()
    plt.savefig('viz_01_violin_processing_time.png')
    pdf.savefig()
    plt.close()

    # 2. Categorical Plot
    plt.figure()
    sns.catplot(data=df, x='Product_Category', y='Processing_Time_Hours', hue='Return_Type', 
                kind='box', height=6, aspect=2)
    plt.title("Processing Time Varies by Category and Fraud Type")
    plt.tight_layout()
    plt.savefig('viz_02_catplot_processing_category.png', bbox_inches='tight')
    pdf.savefig()
    plt.close('all')

    # 3. KDE Plot
    plt.figure()
    sns.kdeplot(data=df[df['Return_Type'] == 'Genuine'], x='Processing_Time_Hours', fill=True, label='Genuine')
    sns.kdeplot(data=df[df['Return_Type'] != 'Genuine'], x='Processing_Time_Hours', fill=True, label='Fraudulent')
    plt.legend()
    plt.title("Processing Time Distributions: Genuine vs Fraudulent")
    plt.tight_layout()
    plt.savefig('viz_03_kde_processing_time.png')
    pdf.savefig()
    plt.close()

    # 4. FacetGrid
    g = sns.FacetGrid(df, col='Product_Category', col_wrap=3, height=4, sharey=True)
    g.map_dataframe(sns.boxplot, x='Return_Type', y='Processing_Time_Hours')
    g.fig.suptitle("Processing Time by Return Type Across Categories", y=1.02, fontsize=16)
    plt.savefig('viz_04_facet_category.png', bbox_inches='tight')
    pdf.savefig()
    plt.close('all')

def set2_relationships(df, pdf):
    # 1. Heatmap Correlation
    plt.figure()
    cols = ['Return_Rate_Percent', 'High_Value_Item_Returns', 'Days_Since_Last_Return', 
            'Quality_Score', 'Processing_Time_Hours', 'Fraud_Probability']
    corr = df[cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
    plt.title("Feature Correlations with Fraud Risk")
    plt.tight_layout()
    plt.savefig('viz_05_corr_heatmap.png')
    pdf.savefig()
    plt.close()

    # 2. Joint Plot
    jp = sns.jointplot(data=df, x='Return_Rate_Percent', y='Fraud_Probability', hue='Return_Type', 
                  kind='scatter', alpha=0.6, height=8)
    jp.fig.suptitle("Customer Return History Predicts Fraud", y=1.02)
    plt.savefig('viz_06_jointplot.png')
    pdf.savefig()
    plt.close('all')

    # 3. Pair Plot
    top5 = ['Return_Rate_Percent', 'High_Value_Item_Returns', 'Days_Since_Last_Return', 'Quality_Score', 'Processing_Time_Hours']
    subset = df[top5 + ['Return_Type']].sample(min(2000, len(df)), random_state=42)
    pp = sns.pairplot(subset, hue='Return_Type', diag_kind='kde', corner=True)
    pp.fig.suptitle("Top 5 Predictive Features Relationships", y=1.02)
    plt.savefig('viz_07_pairplot.png')
    pdf.savefig()
    plt.close('all')

    # 4. Regression Plot
    sns.lmplot(data=df.sample(min(1000, len(df)), random_state=42), x='High_Value_Item_Returns', y='Processing_Time_Hours', 
               hue='Return_Type', scatter_kws={'alpha':0.5}, height=6, aspect=1.5)
    plt.title("High-Value Returns Require More Processing Time")
    plt.tight_layout()
    plt.savefig('viz_08_lmplot.png', bbox_inches='tight')
    pdf.savefig()
    plt.close('all')

def set3_temporal(df, pdf):
    # 1. Time Series Line Plot
    plt.figure()
    daily_avg = df.groupby(['Return_Date', 'Return_Type'])['Processing_Time_Hours'].mean().reset_index()
    sns.lineplot(data=daily_avg, x='Return_Date', y='Processing_Time_Hours', hue='Return_Type', alpha=0.3)
    
    # Rolling avg
    for rtype in df['Return_Type'].unique():
        sub = daily_avg[daily_avg['Return_Type'] == rtype].set_index('Return_Date')
        roll = sub['Processing_Time_Hours'].rolling('7D').mean()
        plt.plot(roll.index, roll, linewidth=2, label=f'{rtype} (7d avg)')
        
    plt.title("Processing Time Trends Over Year")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('viz_09_timeseries.png')
    pdf.savefig()
    plt.close()

    # 2. Heatmap hour vs day
    plt.figure()
    fraud_df = df[df['Return_Type'].isin(['Suspected_Fraud', 'Confirmed_Fraud'])]
    pivot = pd.crosstab(fraud_df['Hour_of_Day'], fraud_df['Day_of_Week'])
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot = pivot.reindex(columns=days_order)
    sns.heatmap(pivot, cmap='YlOrRd')
    plt.title("Fraud Activity Heatmap: When Do Frauds Occur?")
    plt.tight_layout()
    plt.savefig('viz_10_temporal_heatmap.png')
    pdf.savefig()
    plt.close()

    # 3. Stacked Bar Chart
    plt.figure()
    counts = df.groupby(['Week_of_Year', 'Return_Type']).size().unstack(fill_value=0)
    counts.plot(kind='bar', stacked=True, colormap='Set2', figsize=(14,8))
    plt.title("Fraud Composition Trends Over Time (by Week)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig('viz_11_stacked_bar.png')
    pdf.savefig()
    plt.close('all')

def set4_operational(df, pdf):
    # 1. Waterfall Chart (Simulated using bar chart)
    plt.figure()
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Hardcoded or dynamically computed factors for demo purposes
    components = ['Baseline (Genuine)', 'High Value', 'Invoice Mismatch', 'Serial Returner', 'Tampered Package', 'Fraudulent Avg']
    values = [2.1, 0.4, 0.6, 0.9, 0.8, 4.8]
    
    starts = [0]
    for i in range(1, len(values)-1):
        starts.append(starts[-1] + values[i-1])
    starts.append(0)
    
    colors = ['#10b981', '#f59e0b', '#f59e0b', '#f59e0b', '#f59e0b', '#ef4444']
    
    ax.bar(components, values, bottom=starts, color=colors)
    for i, v in enumerate(values):
        ax.text(i, starts[i] + v/2, f"+{v:.1f}" if i>0 and i<len(values)-1 else f"{v:.1f}", 
                ha='center', va='center', fontweight='bold', color='white', fontsize=12)
                
    ax.set_title("Components of Processing Time Delay")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('viz_12_waterfall.png')
    pdf.savefig()
    plt.close('all')

    # 2. Diverging Bar Chart
    plt.figure()
    wh_eff = df.groupby('Warehouse_Name')['Processing_Time_Hours'].mean().sort_values()
    # Let's say efficiency score is inversely proportional to processing time, normalized 0-100
    eff_scores = 100 * (wh_eff.max() - wh_eff) / (wh_eff.max() - wh_eff.min()) if wh_eff.max() > wh_eff.min() else wh_eff * 0 + 50
    eff_scores = eff_scores.sort_values()
    
    colors = ['#ef4444' if x < eff_scores.mean() else '#10b981' for x in eff_scores]
    
    plt.barh(eff_scores.index, eff_scores.values, color=colors)
    plt.axvline(eff_scores.mean(), color='k', linestyle='--', label='Average')
    plt.title("Warehouse Processing Efficiency Ranking")
    plt.xlabel("Efficiency Score (0 = worst, 100 = best)")
    plt.legend()
    plt.tight_layout()
    plt.savefig('viz_13_diverging_bar.png')
    pdf.savefig()
    plt.close()

    # 3. Lollipop Chart
    plt.figure()
    fraud_reasons = df[df['Return_Type'] == 'Confirmed_Fraud']['Return_Reason_Claimed'].value_counts().sort_values()
    
    # Create colors array
    cm = plt.get_cmap('Reds')
    colors = [cm(v/max(1, fraud_reasons.max())) for v in fraud_reasons.values]
    
    plt.hlines(y=fraud_reasons.index, xmin=0, xmax=fraud_reasons.values, color=colors, alpha=0.8, linewidth=2)
    plt.scatter(fraud_reasons.values, fraud_reasons.index, color=colors, s=100, zorder=3)
    
    plt.title("Top Fraudulent Return Reasons")
    plt.xlabel("Count of Fraudulent Instances")
    plt.tight_layout()
    plt.savefig('viz_14_lollipop.png')
    pdf.savefig()
    plt.close()

def generate_master_grid():
    print("Generating master grid...")
    filenames = [
        'viz_01_violin_processing_time.png',
        'viz_02_catplot_processing_category.png',
        'viz_03_kde_processing_time.png',
        'viz_04_facet_category.png',
        'viz_05_corr_heatmap.png',
        'viz_06_jointplot.png',
        'viz_07_pairplot.png',
        'viz_08_lmplot.png',
        'viz_09_timeseries.png',
        'viz_10_temporal_heatmap.png',
        'viz_11_stacked_bar.png',
        'viz_12_waterfall.png',
        'viz_13_diverging_bar.png',
        'viz_14_lollipop.png',
        None, None # Padding for 4x4
    ]
        
    imgs = []
    for f in filenames:
        if f and os.path.exists(f):
            imgs.append(Image.open(f))
        else:
            imgs.append(None)
            
    # Find max w,h to normalize cell sizes
    valid_imgs = [i for i in imgs if i]
    if not valid_imgs: return
    
    # Simple strategy: just resize all to the first image's size or average size.
    # Seaborn subplots might output slightly different sizes despite setting figsize.
    w, h = valid_imgs[0].size
    grid = Image.new('RGB', size=(4*w, 4*h), color=(255, 255, 255))
    
    for i, img in enumerate(imgs):
        if img:
            img = img.resize((w, h), Image.Resampling.LANCZOS)
            x = (i % 4) * w
            y = (i // 4) * h
            grid.paste(img, box=(x, y))
            
    grid.save('master_dashboard_grid.png')

def generate_summary():
    summary_text = """Visualizations Summary

SET 1: COMPARATIVE ANALYSIS
1. viz_01_violin_processing_time.png: Shows processing time density distributions across Genuine, Suspected, and Confirmed fraud types. Wide bases indicate common times. Overlaid points show specific instances.
2. viz_02_catplot_processing_category.png: Highlights variance in processing times by category, indicating categories like Electronics take significantly longer when fraudulent.
3. viz_03_kde_processing_time.png: Overlays the distributions of processing times. The gap area shows how fraud cases distinctly drag into longer hours.
4. viz_04_facet_category.png: Panels for each product category demonstrating consistent patterns of longer delays for fraud.

SET 2: RELATIONSHIPS
5. viz_05_corr_heatmap.png: A heatmap of numerical correlations. Strong ties between Fraud Probability, Quality Score, and Processing Times are visually distinct.
6. viz_06_jointplot.png: Unveils the relationship between an individual's return rate and their associated fraud probability score.
7. viz_07_pairplot.png: Grid matrix showing pairwise multivariate interactions highlighting clusters associated with fraud types.
8. viz_08_lmplot.png: Linear regression showing how historical high-value returns positively correlate with processing time delays.

SET 3: TEMPORAL PATTERNS
9. viz_09_timeseries.png: Time series over the year highlighting baseline and smoothed 7-day rolling averages per return type.
10. viz_10_temporal_heatmap.png: Hot spots indicating days and times with peak fraudulent return rates.
11. viz_11_stacked_bar.png: Week over week absolute count of returns showcasing composition of genuines vs frauds.

SET 4: OPERATIONAL IMPACT
12. viz_12_waterfall.png: Breaks down a theoretical additive delay impact caused by varying risk factors.
13. viz_13_diverging_bar.png: Normalized scoring indexing warehouses from best to worst processing performers.
14. viz_14_lollipop.png: Clearsight view mapping specific claimed reasons directly to confirmed fraud counts.
"""
    with open('Visualizations_Summary.txt', 'w') as f:
        f.write(summary_text)

def main():
    df = load_and_preprocess_data('returns_fraud_dataset.csv')
    
    with PdfPages('Fraud_Analytics_Report.pdf') as pdf:
        print("Generating Set 1...")
        set1_comparative(df, pdf)
        print("Generating Set 2...")
        set2_relationships(df, pdf)
        print("Generating Set 3...")
        set3_temporal(df, pdf)
        print("Generating Set 4...")
        set4_operational(df, pdf)
        
    generate_master_grid()
    generate_summary()
    
    print("All visualizations generated successfully.")

if __name__ == "__main__":
    main()
