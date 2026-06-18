# stock_volatility.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from matplotlib.dates import DateFormatter
import os

# Output folder in the same directory as script
enable_output = True
OUTPUT_FOLDER = 'volatility_output'
if enable_output:
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Stock files assumed in the same directory as script
STOCK_FILES = {
    'AAPL': 'AAPL.csv',
    'AMZN': 'AMZN.csv',
    'GOOG': 'GOOG.csv'
}

# Crisis periods
tickers = ['AAPL', 'AMZN', 'GOOG']
PERIODS = {
    'Dot-com Bubble (2000–2002)': ('2000-01-01', '2002-12-31'),
    'Global Financial Crisis (2007–2009)': ('2007-01-01', '2009-12-31'),
    'COVID-19 Pandemic (2020–2021)': ('2020-01-01', '2021-12-31')
}

# Load data
def load_data(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
    df.sort_values('Date', inplace=True)
    return df[['Date', 'Adjusted Close']]

# Calculate daily returns
def calculate_daily_returns(df):
    df = df.copy()
    df['Return'] = df['Adjusted Close'].pct_change()
    return df.dropna()

# Filter by period
def filter_by_period(df, start, end):
    mask = (df['Date'] >= pd.to_datetime(start)) & (df['Date'] <= pd.to_datetime(end))
    return df.loc[mask]

# Calculate volatility
def calculate_volatility(df):
    if df.empty:
        return 0.0
    returns = df['Return']
    mean_return = returns.mean()
    vol = np.sqrt(((returns - mean_return) ** 2).sum() / (len(returns) - 1))
    return vol

# Plot returns for a given period
# Adjusted to increase figure size and use subplots_adjust to avoid layout warnings

def plot_all_returns(returns_dict, period_name):
    plt.figure(figsize=(16, 8))  # Increase figure size

    for symbol, df in returns_dict.items():
        if df.empty:
            continue
        smoothed = df['Return'].rolling(window=5).mean()
        plt.plot(df['Date'], smoothed, label=f'{symbol} (5-day MA)')
        idx = df['Return'].abs().idxmax()
        date = df.at[idx, 'Date']
        value = df.at[idx, 'Return']
        plt.axvline(date, linestyle='--', alpha=0.3)
        plt.text(date, value, f'{symbol}\n{date.date()}', rotation=90,
                 va='center', fontsize=8, alpha=0.7)

    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.title(f'Stock Daily Returns Comparison ({period_name})')
    plt.xlabel('Date')
    plt.ylabel('Smoothed Daily Return')
    plt.legend(title='Company', loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.gca().xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)

    # Use subplots_adjust to ensure labels fit
    plt.subplots_adjust(top=0.92, bottom=0.1, left=0.07, right=0.95)

    if enable_output:
        plt.savefig(os.path.join(OUTPUT_FOLDER, f"{period_name.replace(':','-')}.png"),
                    bbox_inches='tight', pad_inches=0.1)
    plt.show()

# Analyze single stock
def analyze_stock(symbol, start, end):
    df = load_data(STOCK_FILES[symbol])
    df_ret = calculate_daily_returns(df)
    df_period = filter_by_period(df_ret, start, end)
    vol = calculate_volatility(df_period)
    print(f"{symbol} Volatility ({start} to {end}): {vol:.6f}")
    if enable_output and not df_period.empty:
        df_period.to_csv(os.path.join(OUTPUT_FOLDER, f"{symbol}_{start}_{end}.csv"), index=False)
    return df_period, vol

# Main execution
def main():
    summary = []
    for period_name, (start, end) in PERIODS.items():
        print(f"\n===== {period_name} =====")
        returns_data = {}
        for symbol in tickers:
            df_period, vol = analyze_stock(symbol, start, end)
            returns_data[symbol] = df_period
            summary.append({'Period': period_name, 'Company': symbol, 'Volatility': vol})
        plot_all_returns(returns_data, period_name)
    summary_df = pd.DataFrame(summary)
    if enable_output:
        summary_df.to_csv(os.path.join(OUTPUT_FOLDER, 'volatility_summary.csv'), index=False)
    print("\n✅ Analysis complete.")

if __name__ == '__main__':
    main()
