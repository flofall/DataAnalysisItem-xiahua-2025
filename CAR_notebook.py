# %% [markdown]
# # CAR Analysis 2.0 — Enhanced Data Analysis and Visualization
# **Author: Jun (Optimized Version)**  
# Performs data validation and provides rich visualizations before calculating CAR.

# %%
# ## 0. Environment and Parameter Setup
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
from tqdm import tqdm
from matplotlib.ticker import FuncFormatter
import matplotlib.dates as mdates
from IPython.display import display

warnings.filterwarnings('ignore')  # Suppress unnecessary warnings

# Configuration Parameters
DATA_DIR = Path('.')
TICKERS  = ['AAPL', 'AMZN', 'GOOG']
FILES    = {t: f'{t}.csv' for t in TICKERS}

# Crisis Period Definitions
CRISES = {
    'DotCom_2000_2002': ('2000-01-03', '2002-12-31'),
    'GFC_2007_2009'   : ('2007-07-01', '2009-06-30'),
    'COVID_2020_2021' : ('2020-02-19', '2021-08-31')
}

# Model Parameters
USE_MARKET_MODEL = False  # Switch to True when market index data is available
MARKET_FILE = 'SP500.csv'
ESTIMATION_WINDOW = 250  # Estimation window days
ESTIMATION_GAP = 30     # Gap between event and estimation windows

# Visualization Settings
plt.style.use('ggplot')
COLORS = {'AAPL': '#1f77b4', 'AMZN': '#ff7f0e', 'GOOG': '#2ca02c'}  # Custom colors
OUTPUT_DPI = 150  # Output image DPI

# %%
# ## 1. Enhanced Data Loading and Checking Function
def smart_load_csv(path: Path, verbose=True) -> pd.DataFrame:
    """
    Enhanced CSV loading function that supports multiple data formats and column name recognition.
    
    Parameters:
        path: Path to CSV file
        verbose: Whether to print detailed information
        
    Returns:
        Standardized DataFrame: ['Date', 'AdjClose', 'Volume', 'Open', 'High', 'Low', 'Close']
    """
    if verbose:
        print(f"Loading {path.name}...")
    
    # Try to read the file
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Cannot read {path.name}: {e}")
    
    # Column name mapping - support more possible column names
    column_mapping = {
        'date': ['date', 'timestamp', 'time', 'trading_date', 'trade_date'],
        'adjclose': ['adj close', 'adjusted close', 'adjclose', 'adj_close', 'adjusted_close', 'adjusted close price'],
        'volume': ['volume', 'vol', 'trading volume', 'trade_volume'],
        'open': ['open', 'opening price', 'open price'],
        'high': ['high', 'highest price', 'high price'],
        'low': ['low', 'lowest price', 'low price'],
        'close': ['close', 'closing price', 'close price']
    }
    
    # Create result DataFrame
    result_df = pd.DataFrame()
    
    # Process date column
    date_candidates = [c for c in df.columns if c.lower() in column_mapping['date']]
    if not date_candidates:
        raise ValueError(f'{path.name}: Date column not found')
    
    date_col = date_candidates[0]
    # Try multiple date formats
    for date_first in [True, False]:
        for format_str in [None, '%Y-%m-%d', '%d-%m-%Y', '%m/%d/%Y', '%Y/%m/%d']:
            try:
                if format_str:
                    result_df['Date'] = pd.to_datetime(df[date_col], format=format_str)
                else:
                    result_df['Date'] = pd.to_datetime(df[date_col], dayfirst=date_first)
                
                if result_df['Date'].notna().all():
                    break
            except:
                continue
        if 'Date' in result_df and result_df['Date'].notna().all():
            break
    
    if 'Date' not in result_df or result_df['Date'].isna().any():
        raise ValueError(f'{path.name}: Date parsing failed, please check format')
    
    # Process other columns
    for std_name, possible_names in column_mapping.items():
        if std_name == 'date':  # Already processed
            continue
            
        candidates = [c for c in df.columns if c.lower() in possible_names]
        if candidates:
            col_name = candidates[0]
            std_col_name = std_name.capitalize()
            result_df[std_col_name] = pd.to_numeric(df[col_name], errors='coerce')
    
    # Ensure AdjClose exists
    if 'AdjClose' not in result_df:
        # If no AdjClose but have Close, use Close instead
        if 'Close' in result_df:
            result_df['AdjClose'] = result_df['Close']
        else:
            raise ValueError(f'{path.name}: Missing Adjusted Close column')
    
    # Sort and drop missing values
    result_df = result_df.sort_values('Date').reset_index(drop=True)
    
    # Print data summary
    if verbose:
        print(f"  ✓ Loading complete: {len(result_df)} rows, date range: {result_df['Date'].min().date()} to {result_df['Date'].max().date()}")
        missing = result_df['AdjClose'].isna().sum()
        if missing > 0:
            print(f"  ⚠️ Warning: {missing} missing values in AdjClose column")
    
    return result_df

# %%
# ## 2. Batch Loading and Enhanced Data Checking
print("Starting data loading and checking...")
prices = {}
volume = {}
full_data = {}
summary = []

# Load stock data
for tkr, file in FILES.items():
    try:
        df = smart_load_csv(DATA_DIR / file)
        prices[tkr] = df.set_index('Date')['AdjClose']
        
        # Try to get volume data
        if 'Volume' in df.columns:
            volume[tkr] = df.set_index('Date')['Volume']
        
        # Save complete dataset for later analysis
        full_data[tkr] = df.set_index('Date')
        
        # Summary information
        summary.append({
            'Ticker': tkr,
            'Rows': len(df),
            'Start': df['Date'].min().date(),
            'End': df['Date'].max().date(),
            'Trading_Days': len(df),
            'AdjClose_Nulls': df['AdjClose'].isna().sum(),
            'Min_Price': df['AdjClose'].min(),
            'Max_Price': df['AdjClose'].max(),
            'Has_Volume': 'Volume' in df.columns
        })
    except Exception as e:
        print(f"⚠️ Error loading {tkr} data: {e}")

# Create summary table
summary_df = pd.DataFrame(summary)
print("\nData Summary:")
display(summary_df)

# %% [markdown]
# ## 3. Data Visualization: Price Trends
# Visualize stock price trends before calculating CAR

# %%
# Plot price trends
plt.figure(figsize=(12, 8))

for tkr, price_series in prices.items():
    plt.plot(price_series.index, price_series, label=tkr, color=COLORS.get(tkr), alpha=0.8)

# Add shadow areas for crisis periods
for crisis, (start, end) in CRISES.items():
    plt.axvspan(pd.to_datetime(start), pd.to_datetime(end), 
                color='gray', alpha=0.2, label=crisis if crisis not in plt.gca().get_legend_handles_labels()[1] else "")

# Format the chart
plt.title('Stock Price Trends and Crisis Periods', fontsize=14)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Adjusted Close Price', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(DATA_DIR / 'price_trends.png', dpi=OUTPUT_DPI)
plt.show()

# %%
# ## 4. Calculate Daily Returns
print("Calculating daily returns...")
returns = {}

for tkr, price_series in prices.items():
    # Calculate logarithmic returns
    returns[tkr] = np.log(price_series / price_series.shift(1)).dropna()
    
    # Output return statistics
    print(f"{tkr} Return Statistics:")
    stats = returns[tkr].describe()
    display(stats)
    
    # Plot return distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(returns[tkr], kde=True, color=COLORS.get(tkr))
    plt.title(f'{tkr} Daily Return Distribution', fontsize=14)
    plt.xlabel('Daily Return', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig(DATA_DIR / f'{tkr}_returns_dist.png', dpi=OUTPUT_DPI)
    plt.show()

# %%
# ## 5. Load and Process Market Data if Market Model is Enabled
market_returns = None
if USE_MARKET_MODEL:
    try:
        print("Loading market index data...")
        mkt_df = smart_load_csv(DATA_DIR / MARKET_FILE)
        market_prices = mkt_df.set_index('Date')['AdjClose']
        market_returns = np.log(market_prices / market_prices.shift(1)).dropna()
        
        # Display market return statistics
        print("Market Return Statistics:")
        display(market_returns.describe())
    except Exception as e:
        print(f"⚠️ Error loading market data: {e}")
        print("Will use mean model instead of market model")
        USE_MARKET_MODEL = False

# %%
# ## 6. Enhanced CAR Calculation Function
def calc_car(returns, event_start, event_end, market_returns=None, lookback=ESTIMATION_WINDOW, gap=ESTIMATION_GAP):
    """
    Calculate Cumulative Abnormal Return (CAR)
    
    Parameters:
        returns: Stock return series
        event_start: Event window start date
        event_end: Event window end date
        market_returns: Market return series (required for market model)
        lookback: Estimation window length (trading days)
        gap: Gap between estimation and event windows (trading days)
        
    Returns:
        car_series: Cumulative abnormal return series
        model_params: Model parameters dictionary
        event_ar: Abnormal return series
    """
    # Ensure consistent date format
    start_date = pd.to_datetime(event_start)
    end_date = pd.to_datetime(event_end)
    
    # Extract event window returns
    event_returns = returns.loc[start_date:end_date]
    if len(event_returns) == 0:
        raise ValueError(f"No data in event window from {start_date} to {end_date}")
    
    # Extract estimation window data
    est_end = start_date - pd.Timedelta(days=gap)
    # To ensure sufficient trading days, go back 3x the estimation window
    est_start = est_end - pd.Timedelta(days=lookback * 3)
    est_returns = returns.loc[est_start:est_end]
    
    # Ensure sufficient estimation data
    if len(est_returns) < lookback * 0.7:  # Allow 30% missing
        raise ValueError(f"Insufficient data in estimation window, only {len(est_returns)} trading days, need at least {int(lookback * 0.7)}")
    
    # Keep only the most recent lookback trading days
    if len(est_returns) > lookback:
        est_returns = est_returns.iloc[-lookback:]
    
    # Calculate abnormal returns
    model_params = {}
    if market_returns is not None and USE_MARKET_MODEL:
        # Market model: AR_t = R_t - (α + β * R_m,t)
        # Ensure market returns overlap with stock returns in estimation window
        est_market = market_returns.loc[est_returns.index.min():est_returns.index.max()]
        # Ensure index alignment
        aligned_est = est_returns.reindex(est_market.index).dropna()
        aligned_market = est_market.reindex(aligned_est.index).dropna()
        
        if len(aligned_est) < lookback * 0.5:  # If too few data after alignment, fall back to mean model
            print(f"⚠️ Insufficient aligned market data in estimation window, using mean model instead")
            mu = est_returns.mean()
            model_params = {'model': 'mean', 'mu': mu}
            event_ar = event_returns - mu
        else:
            # Calculate Beta and Alpha
            beta = np.cov(aligned_est, aligned_market)[0,1] / np.var(aligned_market)
            alpha = aligned_est.mean() - beta * aligned_market.mean()
            model_params = {'model': 'market', 'alpha': alpha, 'beta': beta}
            
            # Calculate expected returns in event window
            event_market = market_returns.loc[start_date:end_date]
            expected_returns = alpha + beta * event_market
            # Handle possible date mismatches in event window
            expected_returns = expected_returns.reindex(event_returns.index)
            event_ar = event_returns - expected_returns
    else:
        # Mean model: AR_t = R_t - μ
        mu = est_returns.mean()
        model_params = {'model': 'mean', 'mu': mu}
        event_ar = event_returns - mu
    
    # Calculate CAR
    car = event_ar.cumsum()
    
    return car, model_params, event_ar

# %%
# ## 7. Enhanced CAR Analysis
print("\nStarting CAR calculation...")
results = []
car_data = {}  # Save CAR calculation results for later analysis
plot_dir = DATA_DIR / 'car_plots'
plot_dir.mkdir(exist_ok=True)

# Create comparison charts for each crisis
crisis_plots = {}
for crisis in CRISES.keys():
    crisis_plots[crisis] = plt.figure(figsize=(12, 8))

# Use progress bar to track calculation progress
total_calculations = len(CRISES) * len(TICKERS)
with tqdm(total=total_calculations) as pbar:
    for crisis, (start, end) in CRISES.items():
        crisis_car_data = {}  # Current crisis CAR data
        
        for tkr in TICKERS:
            pbar.set_description(f"Processing {tkr}-{crisis}")
            
            try:
                # Ensure return data exists
                if tkr not in returns:
                    print(f"⚠️ {tkr} missing return data, skipped")
                    pbar.update(1)
                    continue
                
                # Calculate CAR
                car, model_params, ar = calc_car(
                    returns[tkr], 
                    start, 
                    end, 
                    market_returns=market_returns if USE_MARKET_MODEL else None
                )
                
                # Skip if CAR is empty
                if car.empty:
                    print(f"⚠️ {tkr} has insufficient data during {crisis} to calculate CAR, skipped")
                    pbar.update(1)
                    continue
                
                # Save data
                crisis_car_data[tkr] = car
                if crisis not in car_data:
                    car_data[crisis] = {}
                car_data[crisis][tkr] = car
                
                # Calculate CAR statistics
                car_stats = {
                    'Crisis': crisis,
                    'Ticker': tkr,
                    'Start_Date': car.index[0].date(),
                    'End_Date': car.index[-1].date(),
                    'Trading_Days': len(car),
                    'Final_CAR': car.iloc[-1],
                    'Min_CAR': car.min(),
                    'Min_CAR_Date': car.idxmin().date(),
                    'Max_CAR': car.max(),
                    'Max_CAR_Date': car.idxmax().date(),
                    'CAR_Volatility': car.std(),
                    'Model': model_params['model']
                }
                
                # Add market model parameters
                if model_params['model'] == 'market':
                    car_stats['Alpha'] = model_params['alpha']
                    car_stats['Beta'] = model_params['beta']
                else:
                    car_stats['Expected_Return'] = model_params['mu']
                
                results.append(car_stats)
                
                # Plot individual stock CAR
                plt.figure(figsize=(10, 6))
                plt.plot(car.index, car.values, label=f'{tkr} CAR', color=COLORS.get(tkr), linewidth=2)
                plt.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7)
                
                # Mark minimum and maximum CAR points
                min_idx = car.idxmin()
                max_idx = car.idxmax()
                plt.scatter([min_idx], [car.loc[min_idx]], color='red', s=50, zorder=5)
                plt.scatter([max_idx], [car.loc[max_idx]], color='green', s=50, zorder=5)
                plt.annotate(f'Min: {car.loc[min_idx]:.2%}', (min_idx, car.loc[min_idx]), 
                             textcoords="offset points", xytext=(0,10), ha='center')
                plt.annotate(f'Max: {car.loc[max_idx]:.2%}', (max_idx, car.loc[max_idx]), 
                             textcoords="offset points", xytext=(0,10), ha='center')
                
                # Format chart
                plt.title(f'{tkr} CAR — {crisis.replace("_"," ")}', fontsize=14)
                plt.legend(loc='best')
                plt.ylabel('Cumulative Abnormal Return (CAR)', fontsize=12)
                plt.xlabel('Date', fontsize=12)
                plt.grid(True, alpha=0.3)
                # Format y-axis as percentage
                plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
                
                # Date axis optimization
                plt.gcf().autofmt_xdate()
                date_format = mdates.DateFormatter('%Y-%m-%d')
                plt.gca().xaxis.set_major_formatter(date_format)
                plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
                
                plt.tight_layout()
                plt.savefig(plot_dir / f'{tkr}_{crisis}_car.png', dpi=OUTPUT_DPI)
                plt.close()
                
                # Add to crisis comparison chart
                plt.figure(crisis_plots[crisis].number)
                plt.plot(car.index, car.values, label=f'{tkr}', color=COLORS.get(tkr), linewidth=2)
                
            except Exception as e:
                print(f"⚠️ Error calculating {tkr}-{crisis}: {e}")
            
            pbar.update(1)

# %%
# ## 8. Complete Crisis Comparison Charts
for crisis, fig in crisis_plots.items():
    plt.figure(fig.number)
    plt.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7)
    plt.title(f'CAR Comparison During {crisis.replace("_"," ")}', fontsize=14)
    plt.legend(loc='best')
    plt.ylabel('Cumulative Abnormal Return (CAR)', fontsize=12)
    plt.xlabel('Date', fontsize=12)
    plt.grid(True, alpha=0.3)
    # Format y-axis as percentage
    plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    
    # Date axis optimization
    plt.gcf().autofmt_xdate()
    date_format = mdates.DateFormatter('%Y-%m-%d')
    plt.gca().xaxis.set_major_formatter(date_format)
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    
    plt.tight_layout()
    plt.savefig(plot_dir / f'{crisis}_comparison.png', dpi=OUTPUT_DPI)
    plt.close()

# %%
# ## 9. Summarize Results
res_df = pd.DataFrame(results)

# Display results
print("\nCAR Analysis Results Summary:")
display(res_df)

# Create easy-to-read summary table
summary_table = pd.pivot_table(
    res_df, 
    values='Final_CAR', 
    index=['Ticker'], 
    columns=['Crisis'],
    aggfunc='first'
)

# Format as percentage
summary_table_percent = summary_table.applymap(lambda x: f"{x:.2%}" if pd.notnull(x) else "N/A")
print("\nFinal CAR Summary (Percentage):")
display(summary_table_percent)

# Plot CAR comparison bar chart
plt.figure(figsize=(12, 8))
summary_table.plot(kind='bar', figsize=(12, 8), width=0.7)
plt.title('Final CAR Comparison Across Different Crisis Periods', fontsize=14)
plt.ylabel('Cumulative Abnormal Return (CAR)', fontsize=12)
plt.xlabel('Company', fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.legend(title='Crisis Period')
# Format y-axis as percentage
plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
plt.tight_layout()
plt.savefig(DATA_DIR / 'car_comparison.png', dpi=OUTPUT_DPI)
plt.show()

# %%
# ## 10. Export Results
# Export detailed results
res_df.to_csv(DATA_DIR / 'car_detailed_results.csv', index=False)

# Export summary table
summary_table.to_csv(DATA_DIR / 'car_summary.csv')

# Print report time and file locations
now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"\n✅ Analysis completed at {now}")
print(f"Detailed results saved to 'car_detailed_results.csv'")
print(f"Summary table saved to 'car_summary.csv'")
print(f"Charts saved to 'car_plots/' directory")