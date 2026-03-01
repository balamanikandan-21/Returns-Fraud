import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def generate_returns_fraud_dataset():
    # Set seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Constraints
    TOTAL_RECORDS = 6000
    INSTAMART_RECORDS = 3500
    BLINKIT_RECORDS = 2500
    
    print("Generating synthetic dataset for Returns Fraud Analysis...")
    print(f"Total Records: {TOTAL_RECORDS} (Instamart: {INSTAMART_RECORDS}, Blinkit: {BLINKIT_RECORDS})")

    # 1. Base Identifiers
    companies = ['Instamart'] * INSTAMART_RECORDS + ['Blinkit'] * BLINKIT_RECORDS
    np.random.shuffle(companies)
    
    warehouses = []
    for c in companies:
        if c == 'Instamart':
            warehouses.append(random.choice(['IN-BLR-WH01', 'IN-BLR-WH02', 'IN-BLR-WH03', 'IN-BLR-WH04', 'IN-BLR-WH05']))
        else:
            warehouses.append(random.choice(['BK-DEL-WH01', 'BK-DEL-WH02', 'BK-DEL-WH03']))
            
    # 2. Dates & Seasonal Patterns
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 12, 31)
    
    def random_date(start, end):
        delta = end - start
        int_delta = (delta.days * 24 * 60 * 60) + delta.seconds
        random_second = random.randrange(int_delta)
        return start + timedelta(seconds=random_second)

    receipt_dates = []
    for _ in range(TOTAL_RECORDS):
        while True:
            d = random_date(start_date, end_date)
            # Seasonal pattern: more returns on weekends (Saturday=5, Sunday=6)
            if d.weekday() >= 5 and random.random() < 0.7:
                receipt_dates.append(d)
                break
            elif d.weekday() < 5 and random.random() < 0.4:
                receipt_dates.append(d)
                break
                
    receipt_dates.sort()
    
    # 3. Base Customer Info
    n_customers = 4000
    customer_ids = [f'CUST_{str(i).zfill(6)}' for i in range(1, n_customers + 1)]
    
    # Customer risk profiles: 10% serial returners with >20% return rate
    serial_returners = set(random.sample(customer_ids, int(n_customers * 0.10)))
    
    customers_for_orders = []
    for _ in range(TOTAL_RECORDS):
        if random.random() < 0.3: # Serial returners account for disproportionate returns
            customers_for_orders.append(random.choice(list(serial_returners)))
        else:
            customers_for_orders.append(random.choice(customer_ids))
            
    # Product Categories
    categories = ['Electronics', 'Fashion', 'Grocery', 'Home', 'Beauty']
    cat_probs = [0.15, 0.25, 0.40, 0.10, 0.10]
    assigned_cats = np.random.choice(categories, TOTAL_RECORDS, p=cat_probs)
    
    # 4. Return Types
    # Gen: 70%, Susp: 20%, Conf: 10%? Wait, prompt says: Genuine (70%), Suspected (20%), Confirmed (5%). This is 95%.
    # We will assume Genuine is 75%, Suspected 20%, Confirmed 5% to equal 100%.
    types = ['Genuine'] * int(TOTAL_RECORDS * 0.75) + ['Suspected_Fraud'] * int(TOTAL_RECORDS * 0.20) + ['Confirmed_Fraud'] * int(TOTAL_RECORDS * 0.05)
    random.shuffle(types)
    
    data = []
    wh_dates_keys = []
    
    for i in range(TOTAL_RECORDS):
        rtype = types[i]
        c_id = customers_for_orders[i]
        cat = assigned_cats[i]
        
        # Category-specific patterns: Electronics have highest fraud
        if rtype == 'Confirmed_Fraud':
            # high chance of Electronics
            cat = np.random.choice(['Electronics', 'Fashion', 'Grocery', 'Home'], p=[0.55, 0.25, 0.05, 0.15])
        elif rtype == 'Suspected_Fraud':
            cat = np.random.choice(['Electronics', 'Fashion', 'Grocery', 'Home'], p=[0.35, 0.35, 0.10, 0.20])
            
        receipt_time = receipt_dates[i]
        date_str = receipt_time.strftime('%Y-%m-%d')
        wh = warehouses[i]
        wh_dates_keys.append(f"{wh}_{date_str}")
        
        # Prices
        if cat == 'Electronics': price = round(random.uniform(2000, 50000), 2)
        elif cat == 'Fashion': price = round(random.uniform(300, 5000), 2)
        elif cat == 'Grocery': price = round(random.uniform(50, 1000), 2)
        elif cat == 'Home': price = round(random.uniform(500, 10000), 2)
        else: price = round(random.uniform(100, 5000), 2)
        
        if rtype != 'Genuine' and random.random() < 0.6:
            price *= 1.5 # high-value item returns context
            
        item_ordered = random.randint(1, 10)
        item_returned = random.randint(1, item_ordered)
        order_amt = price * item_ordered + round(random.uniform(0, 500), 2)
        
        # Conditions & Invoices
        if rtype == 'Genuine':
            rep_cond = random.choice(['Damaged', 'Wrong Size', 'Not Needed', 'Good', 'Defective'])
            qc_cond = rep_cond if rep_cond in ['Damaged', 'Good', 'Defective'] else 'Good'
            invoice_match = 'Yes'
            pkg_int = 'Intact'
            weight_var = round(random.uniform(0, 2), 2)
        elif rtype == 'Suspected_Fraud':
            rep_cond = random.choice(['Damaged', 'Not Needed', 'Wrong Item'])
            qc_cond = random.choice(['Used', 'Fair', 'Damaged', 'Different Item'])
            invoice_match = random.choice(['Yes', 'No'])
            pkg_int = random.choice(['Intact', 'Tampered'])
            weight_var = round(random.uniform(2, 10), 2)
        else: # Confirmed
            rep_cond = random.choice(['Damaged', 'Empty Box', 'Wrong Item', 'Did not match description'])
            qc_cond = random.choice(['Empty Box', 'Wrong Item', 'Used Heavily', 'Fake Product'])
            invoice_match = 'No'
            pkg_int = 'Tampered'
            weight_var = round(random.uniform(10, 50), 2)
            
        # Base Processing times
        if rtype == 'Genuine': base_proc = random.uniform(1, 3)
        elif rtype == 'Suspected_Fraud': base_proc = random.uniform(4, 8)
        else: base_proc = random.uniform(6, 10)
        
        # Customer behavior rules
        if c_id in serial_returners or rtype == 'Confirmed_Fraud':
            total_ret = random.randint(15, 60)
            ret_last_90 = random.randint(5, 25)
            ret_rate = round(random.uniform(20.5, 55.0), 1)
        else:
            total_ret = random.randint(1, 10)
            ret_last_90 = random.randint(0, 3)
            ret_rate = round(random.uniform(1.0, 15.0), 1)
            
        # Outcome Labels
        fraud_prob = round(random.uniform(0.01, 0.15), 2) if rtype == 'Genuine' else (round(random.uniform(0.50, 0.85), 2) if rtype == 'Suspected_Fraud' else round(random.uniform(0.85, 0.99), 2))
        
        data.append({
            'Return_ID': f"RET_2024_{str(i+1).zfill(6)}",
            'Order_ID': f"ORD_{random.randint(1000000, 9999999)}",
            'Customer_ID': c_id,
            'Warehouse_ID': wh,
            'Warehouse_Name': f"{companies[i]} WH {wh[-2:]}",
            'Company': companies[i],
            'Return_Receipt_DateTime': receipt_time,
            'Return_Date': receipt_time.date(),
            'Hour_of_Day': receipt_time.hour,
            
            'Product_Category': cat,
            'Product_Price_INR': price,
            'Order_Amount_INR': order_amt,
            'Item_Count_Ordered': item_ordered,
            'Item_Count_Returned': item_returned,
            'Item_Condition_Reported': rep_cond,
            'Item_Condition_QC': qc_cond,
            'Weight_KG': round(random.uniform(0.1, 15.0), 2),
            
            'Return_Reason_Claimed': random.choice(['Defective', 'Changed Mind', 'Poor Quality', 'Wrong Item Shipped']),
            'Return_Reason_Category': random.choice(['Quality', 'Preference', 'Fulfillment Error']),
            'RMA_Number': f"RMA_{random.randint(100000, 999999)}",
            'Return_Authorization_Status': random.choice(['Authorized', 'Pending', 'Auto-Approved']) if rtype == 'Genuine' else 'Pending',
            'Return_Notes': f"Customer reported {rep_cond}",
            
            'Total_Returns_Customer': total_ret,
            'Returns_Last_90_Days': ret_last_90,
            'Return_Rate_Percent': ret_rate,
            'High_Value_Item_Returns': random.randint(1, 10) if price > 5000 and rtype != 'Genuine' else random.randint(0, 2),
            'Days_Since_Last_Return': random.randint(1, 365) if total_ret > 1 else 0,
            'Customer_Tenure_Months': random.randint(1, 72),
            
            'Inspection_Level': 'Level 3' if rtype == 'Confirmed_Fraud' else ('Level 2' if rtype == 'Suspected_Fraud' else 'Level 1'),
            'Invoice_Match': invoice_match,
            'Package_Integrity': pkg_int,
            'Weight_Variance_Percent': weight_var,
            'QA_Comments': "Clear" if rtype == 'Genuine' else ("Mismatch found" if rtype == 'Suspected_Fraud' else "Severe discrepancy"),
            'Inspector_ID': f"INSP_{random.randint(10, 99)}",
            'Quality_Score': round(random.uniform(8.0, 10.0), 1) if rtype == 'Genuine' else (round(random.uniform(4.0, 7.9), 1) if rtype == 'Suspected_Fraud' else round(random.uniform(1.0, 3.9), 1)),
            'Recheck_Required': 'Yes' if rtype in ['Suspected_Fraud', 'Confirmed_Fraud'] else 'No',
            
            # Temporary
            'Warehouse_Load_Key': wh_dates_keys[-1],
            'Base_Proc_Hours': base_proc,
            
            'Return_Type': rtype,
            'Fraud_Probability': fraud_prob,
            'Fraud_Flag_Expert': 'Yes' if rtype == 'Confirmed_Fraud' else 'No',
            'Final_Decision': 'Approved' if rtype == 'Genuine' else ('Investigating' if rtype == 'Suspected_Fraud' else 'Rejected')
        })
        
    df = pd.DataFrame(data)
    
    # Simulate realistic Warehouse Load (High load days > 1200 returns conceptually across all categories)
    unique_wh_dates = list(set(wh_dates_keys))
    wh_load_dict = {}
    for wd in unique_wh_dates:
        # Generate generic daily load for the warehouse
        sim_load = int(np.random.normal(800, 200)) # mean 800
        if random.random() < 0.15: # 15% chance of high load day
            sim_load = int(np.random.normal(1300, 150)) # high load > 1200
        wh_load_dict[wd] = max(100, sim_load)
        
    df['Warehouse_Load'] = df['Warehouse_Load_Key'].map(wh_load_dict)
    
    # "Returns_Processed_Today" can be slightly lower or equal to load
    df['Returns_Processed_Today'] = (df['Warehouse_Load'] * np.random.uniform(0.8, 1.0, len(df))).astype(int)
    
    # Apply context processing time delays: High load (>1200) -> 30% increase
    df['Actual_Proc_Hours'] = np.where(df['Warehouse_Load'] > 1200, df['Base_Proc_Hours'] * 1.3, df['Base_Proc_Hours'])
    
    df['QC_Start_DateTime'] = df['Return_Receipt_DateTime'] + pd.to_timedelta(df['Actual_Proc_Hours'] * 0.2, unit='h')
    df['QC_Clearance_DateTime'] = df['Return_Receipt_DateTime'] + pd.to_timedelta(df['Actual_Proc_Hours'], unit='h')
    
    # Sort columns into required sequence where possible, then drop temp
    df = df.drop(columns=['Warehouse_Load_Key', 'Base_Proc_Hours', 'Actual_Proc_Hours'])
    
    # Reorder columns as requested
    cols = [
        'Return_ID', 'Order_ID', 'Customer_ID', 'Warehouse_ID', 'Warehouse_Name', 'Company',
        'Return_Receipt_DateTime', 'QC_Start_DateTime', 'QC_Clearance_DateTime', 'Return_Date', 'Hour_of_Day',
        'Product_Category', 'Product_Price_INR', 'Order_Amount_INR', 'Item_Count_Ordered', 'Item_Count_Returned', 
        'Item_Condition_Reported', 'Item_Condition_QC', 'Weight_KG',
        'Return_Reason_Claimed', 'Return_Reason_Category', 'RMA_Number', 'Return_Authorization_Status', 'Return_Notes',
        'Total_Returns_Customer', 'Returns_Last_90_Days', 'Return_Rate_Percent', 'High_Value_Item_Returns', 
        'Days_Since_Last_Return', 'Customer_Tenure_Months',
        'Inspection_Level', 'Invoice_Match', 'Package_Integrity', 'Weight_Variance_Percent', 'QA_Comments', 
        'Inspector_ID', 'Quality_Score', 'Recheck_Required',
        'Warehouse_Load', 'Returns_Processed_Today',
        'Return_Type', 'Fraud_Probability', 'Fraud_Flag_Expert', 'Final_Decision'
    ]
    df = df[cols]
    
    # Output Saving
    df.to_csv('returns_fraud_dataset.csv', index=False)
    df.to_pickle('returns_fraud_dataset.pkl')
    
    print("\n--- DATASET SUMMARY ---")
    print(f"Shape: {df.shape}")
    print("\nData Types:")
    print(df.dtypes.value_counts())
    
    print("\nFraud Distribution:")
    dist = df['Return_Type'].value_counts(normalize=True) * 100
    for k, v in dist.items():
        print(f"  {k}: {v:.1f}%")
        
    print("\nAverage Processing Times (Hours):")
    df['Process_Time_Hours'] = (df['QC_Clearance_DateTime'] - df['Return_Receipt_DateTime']).dt.total_seconds() / 3600
    avg_times = df.groupby('Return_Type')['Process_Time_Hours'].mean()
    for k, v in avg_times.items():
        print(f"  {k}: {v:.2f} hrs")
        
    print("\n--- SAMPLE ROWS (1 per Return Type) ---")
    samples = df.groupby('Return_Type').apply(lambda x: x.sample(1)).reset_index(drop=True)
    pd.set_option('display.max_columns', None)
    print(samples)
    
    # Print exactly 5 sample rows as requested, showing each return type
    print("\n--- 5 SAMPLE ROWS (Mixed) ---")
    mixed_samples = df.sample(5, random_state=42)
    print(mixed_samples)
    
    print("\nDataset generation completed successfully.")
    print("Files saved: 'returns_fraud_dataset.csv' and 'returns_fraud_dataset.pkl'")

if __name__ == "__main__":
    generate_returns_fraud_dataset()
