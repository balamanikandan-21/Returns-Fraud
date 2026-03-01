import pandas as pd
import json
import datetime
import os

def main():
    print("Loading data from returns_fraud_dataset.csv...")
    try:
        df = pd.read_csv('returns_fraud_dataset.csv')
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # Check and parse dates
    if 'Return_Receipt_DateTime' in df.columns and 'QC_Clearance_DateTime' in df.columns:
        df['Return_Receipt_DateTime'] = pd.to_datetime(df['Return_Receipt_DateTime'], errors='coerce')
        df['QC_Clearance_DateTime'] = pd.to_datetime(df['QC_Clearance_DateTime'], errors='coerce')
        df['Processing_Time'] = (df['QC_Clearance_DateTime'] - df['Return_Receipt_DateTime']).dt.total_seconds() / 3600
        df['Processing_Time'] = df['Processing_Time'].fillna(0).round(2)
    else:
        df['Processing_Time'] = 0

    if 'Return_Date' in df.columns:
        df['Return_Date_Parsed'] = pd.to_datetime(df['Return_Date'], errors='coerce')
        df['Return_Date_Str'] = df['Return_Date_Parsed'].dt.strftime('%Y-%m-%d')
        df['Day_of_Week'] = df['Return_Date_Parsed'].dt.day_name()
    else:
        df['Return_Date_Str'] = '2024-01-01'
        df['Day_of_Week'] = 'Monday'

    # Filter columns to minimize JSON payload
    cols = [
        'Return_ID', 'Return_Date_Str', 'Company', 'Warehouse_Name', 'Product_Category',
        'Return_Type', 'Processing_Time', 'Warehouse_Load', 'Hour_of_Day',
        'Day_of_Week', 'Fraud_Probability', 'Return_Rate_Percent',
        'Customer_ID', 'Return_Reason_Claimed'
    ]
    
    cols_to_keep = [c for c in cols if c in df.columns]
    df_sub = df[cols_to_keep].copy()
    
    # Fill NA
    df_sub = df_sub.fillna({
        'Processing_Time': 0, 'Warehouse_Load': 0, 'Hour_of_Day': 12,
        'Fraud_Probability': 0, 'Return_Rate_Percent': 0, 'Customer_ID': 'Unknown',
        'Return_Reason_Claimed': 'Unknown', 'Product_Category': 'Unknown'
    })
    
    # Convert to list of dicts
    data_records = df_sub.to_dict(orient='records')
    json_data = json.dumps(data_records)
    
    companies = sorted(df_sub['Company'].dropna().unique().tolist()) if 'Company' in df_sub else []
    warehouses = sorted(df_sub['Warehouse_Name'].dropna().unique().tolist()) if 'Warehouse_Name' in df_sub else []
    categories = sorted(df_sub['Product_Category'].dropna().unique().tolist()) if 'Product_Category' in df_sub else []
    min_date = df_sub['Return_Date_Str'].min()
    max_date = df_sub['Return_Date_Str'].max()
    
    comp_opts = ''.join([f'<option value="{c}">{c}</option>' for c in companies])
    wh_opts = ''.join([f'<option value="{w}">{w}</option>' for w in warehouses])
    cat_opts = ''.join([f'<option value="{c}">{c}</option>' for c in categories])
    now_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Returns Fraud Analysis Dashboard</title>
    <!-- Plotly.js -->
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <!-- Bootstrap CSS -->
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        :root {
            --bg-dark: #0f172a;
            --card-bg: #1e293b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border-color: #334155;
            --accent: #3b82f6;
            --gen-col: #10b981;
            --sus-col: #f59e0b;
            --con-col: #ef4444;
        }
        body {
            background-color: var(--bg-dark);
            color: var(--text-main);
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            margin: 0;
            padding: 20px;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--border-color);
        }
        .header h2 {
            margin: 0;
            font-weight: 700;
            font-size: 1.5rem;
        }
        .filters {
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
            margin-bottom: 24px;
            background: var(--card-bg);
            padding: 16px;
            border-radius: 8px;
            border: 1px solid var(--border-color);
        }
        .filter-group {
            display: flex;
            flex-direction: column;
            gap: 5px;
            min-width: 150px;
        }
        .filter-group label {
            font-size: 0.8rem;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 600;
        }
        select, input[type="date"] {
            background-color: var(--bg-dark);
            color: var(--text-main);
            border: 1px solid var(--border-color);
            padding: 8px 12px;
            border-radius: 4px;
            font-size: 0.9rem;
            outline: none;
        }
        select:focus, input[type="date"]:focus {
            border-color: var(--accent);
        }
        .metric-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 20px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .metric-title {
            font-size: 0.85rem;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 600;
            margin-bottom: 8px;
        }
        .metric-val {
            font-size: 1.8rem;
            font-weight: 700;
            margin: 0;
        }
        .chart-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 20px;
        }
        .chart-title {
            font-size: 1rem;
            font-weight: 600;
            margin-bottom: 12px;
            color: var(--text-main);
        }
        .chart-container {
            width: 100%;
            height: 350px;
        }
        .grid-row {
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
        }
        .col-half { flex: 1; min-width: 0; }
        .col-third { flex: 1; min-width: 0; }
        
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 10px; text-align: left; border-bottom: 1px solid var(--border-color); font-size: 0.9rem; }
        th { color: var(--text-muted); font-weight: 600; text-transform: uppercase; font-size: 0.8rem; }
        
        .badge { padding: 4px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 600; }
        .badge-genuine { background: rgba(16, 185, 129, 0.2); color: var(--gen-col); }
        .badge-suspected { background: rgba(245, 158, 11, 0.2); color: var(--sus-col); }
        .badge-confirmed { background: rgba(239, 68, 68, 0.2); color: var(--con-col); }
        
        #last-refreshed { font-size: 0.8rem; color: var(--text-muted); }
        .action-btn { 
            background: var(--accent); color: white; border: none; 
            padding: 8px 16px; border-radius: 4px; cursor: pointer;
            font-weight: 600; font-size: 0.9rem;
        }
        .action-btn:hover { background: #2563eb; }
    </style>
</head>
<body>

    <div class="header">
        <div>
            <h2>Returns Fraud Monitoring and Analysis</h2>
            <div id="last-refreshed">Last Refreshed: __NOW__</div>
        </div>
        <div>
            <button class="action-btn" onclick="window.print()">Export PDF</button>
        </div>
    </div>

    <div class="filters">
        <div class="filter-group">
            <label>Company</label>
            <select id="filter-company" onchange="updateDashboard()">
                <option value="All">All Companies</option>
                __COMPANIES_OPT__
            </select>
        </div>
        <div class="filter-group">
            <label>Warehouse</label>
            <select id="filter-warehouse" onchange="updateDashboard()">
                <option value="All">All Warehouses</option>
                __WAREHOUSES_OPT__
            </select>
        </div>
        <div class="filter-group">
            <label>Category</label>
            <select id="filter-category" onchange="updateDashboard()">
                <option value="All">All Categories</option>
                __CATEGORIES_OPT__
            </select>
        </div>
        <div class="filter-group">
            <label>Start Date</label>
            <input type="date" id="filter-start" value="__MIN_DATE__" onchange="updateDashboard()">
        </div>
        <div class="filter-group">
            <label>End Date</label>
            <input type="date" id="filter-end" value="__MAX_DATE__" onchange="updateDashboard()">
        </div>
    </div>

    <!-- ROW 1 -->
    <div class="row mb-4 g-4">
        <div class="col-md-3">
            <div class="metric-card">
                <div class="metric-title">Total Returns</div>
                <div class="metric-val" id="metric-total">0</div>
            </div>
        </div>
        <div class="col-md-3">
            <div class="metric-card">
                <div class="metric-title">Fraud Detection Rate</div>
                <div class="metric-val" id="metric-fraud-rate">0.0%</div>
            </div>
        </div>
        <div class="col-md-3">
            <div class="metric-card">
                <div class="metric-title">Avg Processing Time</div>
                <div class="metric-val" id="metric-proc-time">0.0h</div>
            </div>
        </div>
        <div class="col-md-3">
            <div class="metric-card">
                <div class="metric-title">Warehouse Utilization</div>
                <div class="metric-val" id="metric-wh-util">0.0%</div>
            </div>
        </div>
    </div>

    <!-- ROW 2 -->
    <div class="row mb-4 g-4">
        <div class="col-md-6">
            <div class="chart-card">
                <div class="chart-title">Return Type Distribution</div>
                <div id="chart-pie" class="chart-container"></div>
            </div>
        </div>
        <div class="col-md-6">
            <div class="chart-card">
                <div class="chart-title">Returns by Company</div>
                <div id="chart-company-bar" class="chart-container"></div>
            </div>
        </div>
    </div>

    <!-- ROW 3 -->
    <div class="row mb-4 g-4">
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Processing Time by Return Type</div>
                <div id="chart-proc-bar" class="chart-container"></div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Category vs Warehouse (Avg Time)</div>
                <div id="chart-heatmap-proc" class="chart-container"></div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Proc. Time by Warehouse Load</div>
                <div id="chart-box-load" class="chart-container"></div>
            </div>
        </div>
    </div>

    <!-- ROW 4 -->
    <div class="row mb-4 g-4">
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Daily Fraud Volume</div>
                <div id="chart-daily-fraud" class="chart-container"></div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Fraud Freq. Hour vs Day</div>
                <div id="chart-heatmap-freq" class="chart-container"></div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Return Rate vs Fraud Prob.</div>
                <div id="chart-scatter" class="chart-container"></div>
            </div>
        </div>
    </div>

    <!-- ROW 5 -->
    <div class="row mb-4 g-4">
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Category-wise Fraud Rate</div>
                <div id="chart-cat-fraud" class="chart-container"></div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Top 10 Customers (By Returns)</div>
                <div class="chart-container" style="overflow-y: auto;">
                    <table id="top-customers-table">
                        <thead>
                            <tr>
                                <th>Customer ID</th>
                                <th>Returns</th>
                                <th>Return Rate</th>
                                <th>Status</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                </div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="chart-card">
                <div class="chart-title">Processing Time Trend</div>
                <div id="chart-proc-trend" class="chart-container"></div>
            </div>
        </div>
    </div>

    <div class="chart-card" style="margin-bottom:40px;">
        <div class="chart-title">Summary & Attribution</div>
        <p style="font-size: 0.9rem; color: var(--text-muted); line-height: 1.6;">
            <strong>Data Source Attribution:</strong> Local Data Warehouse (E-commerce Returns System, 2024)<br>
            <strong>Key Findings:</strong> Use the interactive dashboard to isolate bottlenecks, identify high-risk product categories, and actively monitor suspected and confirmed fraudulent returns.
        </p>
    </div>

    <!-- Script Block -->
    <script>
        const rawData = __JSON_DATA__;
        
        // Colors mapping
        const colorMap = {
            'Genuine': '#10b981',
            'Suspected_Fraud': '#f59e0b',
            'Confirmed_Fraud': '#ef4444'
        };
        const accent = '#3b82f6';
        const bgDark = '#0f172a';
        const gridColor = '#334155';
        const textMain = '#f8fafc';

        // Layout template
        const commonLayout = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: textMain, family: 'Inter, sans-serif' },
            margin: { t: 20, r: 20, l: 50, b: 40 },
            xaxis: { gridcolor: gridColor, zerolinecolor: gridColor, title_font: {size: 11} },
            yaxis: { gridcolor: gridColor, zerolinecolor: gridColor, title_font: {size: 11} },
            legend: { orientation: "h", y: -0.2 }
        };

        function updateDashboard() {
            const comp = document.getElementById('filter-company').value;
            const wh = document.getElementById('filter-warehouse').value;
            const cat = document.getElementById('filter-category').value;
            const st = document.getElementById('filter-start').value;
            const en = document.getElementById('filter-end').value;

            const filtered = rawData.filter(d => {
                return (comp === 'All' || d.Company === comp) &&
                       (wh === 'All' || d.Warehouse_Name === wh) &&
                       (cat === 'All' || d.Product_Category === cat) &&
                       (d.Return_Date_Str >= st && d.Return_Date_Str <= en);
            });

            renderMetrics(filtered);
            renderRow2(filtered);
            renderRow3(filtered);
            renderRow4(filtered);
            renderRow5(filtered);
        }

        function renderMetrics(data) {
            const total = data.length;
            const confirmed = data.filter(d => d.Return_Type === 'Confirmed_Fraud').length;
            const fraudRate = total > 0 ? (confirmed / total * 100).toFixed(1) : 0;
            
            const totalProc = data.reduce((sum, d) => sum + d.Processing_Time, 0);
            const avgProc = total > 0 ? (totalProc / total).toFixed(1) : 0;

            const totalLoad = data.reduce((sum, d) => sum + d.Warehouse_Load, 0);
            // Assuming max theoretical load per record is around 2000
            const avgUtil = total > 0 ? ((totalLoad / total) / 2000 * 100).toFixed(1) : 0;

            document.getElementById('metric-total').innerText = total.toLocaleString();
            document.getElementById('metric-fraud-rate').innerText = fraudRate + '%';
            document.getElementById('metric-proc-time').innerText = avgProc + 'h';
            document.getElementById('metric-wh-util').innerText = Math.min(avgUtil, 100).toFixed(1) + '%';
        }

        function renderRow2(data) {
            // Pie chart
            const types = ['Genuine', 'Suspected_Fraud', 'Confirmed_Fraud'];
            const counts = types.map(t => data.filter(d => d.Return_Type === t).length);
            
            Plotly.react('chart-pie', [{
                values: counts,
                labels: ['Genuine', 'Suspected', 'Confirmed'],
                type: 'pie',
                marker: { colors: [colorMap['Genuine'], colorMap['Suspected_Fraud'], colorMap['Confirmed_Fraud']] },
                hole: 0.4
            }], Object.assign({}, commonLayout, {margin: { t: 10, b: 10, l: 10, r: 10 }, showlegend: true}));

            // Bar chart
            const comps = [...new Set(data.map(d => d.Company))];
            const compCounts = comps.map(c => data.filter(d => d.Company === c).length);
            Plotly.react('chart-company-bar', [{
                x: comps, y: compCounts, type: 'bar', marker: { color: accent }
            }], Object.assign({}, commonLayout));
        }

        function mathStdDev(arr) {
            if (arr.length <= 1) return 0;
            const mean = arr.reduce((a, b) => a + b) / arr.length;
            return Math.sqrt(arr.reduce((sq, n) => sq + Math.pow(n - mean, 2), 0) / (arr.length - 1));
        }

        function renderRow3(data) {
            // Bar chart with error bars
            const types = ['Genuine', 'Suspected_Fraud', 'Confirmed_Fraud'];
            const means = [];
            const stds = [];
            types.forEach(t => {
                const vals = data.filter(d => d.Return_Type === t).map(d => d.Processing_Time);
                if (vals.length > 0) {
                    const mean = vals.reduce((a,b)=>a+b)/vals.length;
                    means.push(mean);
                    stds.push(mathStdDev(vals));
                } else {
                    means.push(0); stds.push(0);
                }
            });
            
            Plotly.react('chart-proc-bar', [{
                x: ['Genuine', 'Suspected', 'Confirmed'], y: means,
                error_y: { type: 'data', array: stds, visible: true, color: textMain },
                type: 'bar', marker: { color: [colorMap['Genuine'], colorMap['Suspected_Fraud'], colorMap['Confirmed_Fraud']] }
            }], Object.assign({}, commonLayout, {yaxis: {title: 'Hours'}}));

            // Heatmap
            const cats = [...new Set(data.map(d => d.Product_Category))];
            const whs = [...new Set(data.map(d => d.Warehouse_Name))];
            const z = cats.map(c => whs.map(w => {
                const vals = data.filter(d => d.Product_Category === c && d.Warehouse_Name === w).map(d => d.Processing_Time);
                return vals.length > 0 ? vals.reduce((a,b)=>a+b)/vals.length : null;
            }));
            Plotly.react('chart-heatmap-proc', [{
                x: whs, y: cats, z: z, type: 'heatmap', colorscale: 'Blues'
            }], Object.assign({}, commonLayout, {margin: { l: 80, b: 80, t:20, r:20 } }));

            // Boxplot
            const bins = ['Low (<500)', 'Med (500-1k)', 'High (>1k)'];
            const y_low = data.filter(d => d.Warehouse_Load < 500).map(d => d.Processing_Time);
            const y_med = data.filter(d => d.Warehouse_Load >= 500 && d.Warehouse_Load <= 1000).map(d => d.Processing_Time);
            const y_high = data.filter(d => d.Warehouse_Load > 1000).map(d => d.Processing_Time);
            
            Plotly.react('chart-box-load', [
                { y: y_low, x: Array(y_low.length).fill(bins[0]), type: 'box', name: bins[0], marker: {color: '#60a5fa'} },
                { y: y_med, x: Array(y_med.length).fill(bins[1]), type: 'box', name: bins[1], marker: {color: '#3b82f6'} },
                { y: y_high, x: Array(y_high.length).fill(bins[2]), type: 'box', name: bins[2], marker: {color: '#1d4ed8'} }
            ], Object.assign({}, commonLayout, {showlegend: false, yaxis: {title: 'Hours'}}));
        }

        function renderRow4(data) {
            // Line chart daily fraud
            const dates = [...new Set(data.map(d => d.Return_Date_Str))].sort();
            const fraudVol = dates.map(dt => data.filter(d => d.Return_Date_Str === dt && d.Return_Type === 'Confirmed_Fraud').length);
            
            const rolling = fraudVol.map((val, i, arr) => {
                const start = Math.max(0, i - 6);
                const sub = arr.slice(start, i + 1);
                return sub.reduce((a,b)=>a+b,0) / sub.length;
            });

            Plotly.react('chart-daily-fraud', [
                { x: dates, y: fraudVol, type: 'scatter', mode: 'lines', name: 'Daily', line: {color: gridColor} },
                { x: dates, y: rolling, type: 'scatter', mode: 'lines', name: '7-day Avg', line: {color: colorMap['Confirmed_Fraud'], width: 3} }
            ], Object.assign({}, commonLayout));

            // Heatmap Day vs Hour
            const days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
            const hoursOuter = [...Array(24).keys()]; // 0 to 23
            
            const fraudData = data.filter(d => d.Return_Type === 'Confirmed_Fraud' || d.Return_Type === 'Suspected_Fraud');
            
            const zFreq = hoursOuter.map(h => days.map(day => {
                return fraudData.filter(d => d.Hour_of_Day === h && d.Day_of_Week === day).length;
            }));

            Plotly.react('chart-heatmap-freq', [{
                x: days.map(d => d.slice(0,3)), y: hoursOuter, z: zFreq, type: 'heatmap', colorscale: 'Reds'
            }], Object.assign({}, commonLayout, {yaxis: {title: 'Hour'}, margin: {l: 40, b:40, t:20, r:20} }));

            // Scatter Return Rate vs Fraud Prob
            const cats = [...new Set(data.map(d => d.Product_Category))];
            const traces = cats.map(c => {
                const sub = data.filter(d => d.Product_Category === c);
                return {
                    x: sub.map(d => d.Fraud_Probability),
                    y: sub.map(d => d.Return_Rate_Percent),
                    mode: 'markers',
                    type: 'scatter',
                    name: c,
                    marker: { size: 6, opacity: 0.7 }
                };
            });
            Plotly.react('chart-scatter', traces, 
                Object.assign({}, commonLayout, {xaxis: {title: 'Fraud Prob.'}, yaxis: {title: 'Return Rate %'}})
            );
        }

        function renderRow5(data) {
            // Category-wise fraud rate
            const cats = [...new Set(data.map(d => d.Product_Category))];
            const catRates = cats.map(c => {
                const sub = data.filter(d => d.Product_Category === c);
                const frauds = sub.filter(d => d.Return_Type === 'Confirmed_Fraud').length;
                return sub.length > 0 ? (frauds / sub.length * 100) : 0;
            });
            
            Plotly.react('chart-cat-fraud', [{
                x: cats, y: catRates, type: 'bar', marker: { color: colorMap['Confirmed_Fraud'] }
            }], Object.assign({}, commonLayout, {yaxis: {title: '% Fraud'}}));

            // Top Customers Table
            const custMap = {};
            data.forEach(d => {
                if (!custMap[d.Customer_ID]) {
                    custMap[d.Customer_ID] = { count: 0, frauds: 0, rate: d.Return_Rate_Percent };
                }
                custMap[d.Customer_ID].count += 1;
                if (d.Return_Type === 'Confirmed_Fraud') custMap[d.Customer_ID].frauds += 1;
            });
            const sortedCusts = Object.keys(custMap).map(k => ({id: k, ...custMap[k]}))
                .sort((a,b) => b.count - a.count).slice(0, 10);
                
            let tbody = '';
            sortedCusts.forEach(c => {
                let badgeClass = c.frauds > 0 ? 'badge-confirmed' : 'badge-genuine';
                let txt = c.frauds > 0 ? 'Flagged' : 'Normal';
                tbody += `<tr>
                    <td>${c.id}</td>
                    <td>${c.count}</td>
                    <td>${c.rate}%</td>
                    <td><span class="badge ${badgeClass}">${txt}</span></td>
                </tr>`;
            });
            document.querySelector('#top-customers-table tbody').innerHTML = tbody;

            // Processing Time Trend
            const dates = [...new Set(data.map(d => d.Return_Date_Str))].sort();
            const whs = [...new Set(data.map(d => d.Warehouse_Name))];
            let whTraces = whs.map(w => {
                let dateVals = dates.map(dt => {
                    const sub = data.filter(d => d.Warehouse_Name === w && d.Return_Date_Str === dt);
                    return sub.length > 0 ? sub.reduce((a, val) => a + val.Processing_Time, 0) / sub.length : null;
                });
                return { x: dates, y: dateVals, mode: 'lines', name: w, type: 'scatter', connectgaps: true };
            });
            
            Plotly.react('chart-proc-trend', whTraces, Object.assign({}, commonLayout, {yaxis: {title: 'Avg Hours'}}));
        }

        // Initialize Plotly and add click events
        document.addEventListener('DOMContentLoaded', () => {
            updateDashboard();
            
            // Add tooltips and click drill-down on category chart
            document.getElementById('chart-cat-fraud').on('plotly_click', function(data){
                if(data.points && data.points.length > 0) {
                    let cat = data.points[0].x;
                    alert('Drill down for category: ' + cat + '. Use filters to narrow down.');
                }
            });
        });

    </script>
</body>
</html>"""

    # Replace placeholders
    html_template = html_template.replace('__COMPANIES_OPT__', comp_opts)
    html_template = html_template.replace('__WAREHOUSES_OPT__', wh_opts)
    html_template = html_template.replace('__CATEGORIES_OPT__', cat_opts)
    html_template = html_template.replace('__MIN_DATE__', min_date)
    html_template = html_template.replace('__MAX_DATE__', max_date)
    html_template = html_template.replace('__NOW__', now_str)
    html_template = html_template.replace('__JSON_DATA__', json_data)
    
    with open('fraud_analysis_dashboard.html', 'w', encoding='utf-8') as f:
        f.write(html_template)
        
    print("Dashboard saved to fraud_analysis_dashboard.html")

if __name__ == '__main__':
    main()
