import pandas as pd


# 1. 定义恢复幅度计算函数 计算恢复幅度 = (峰值 - 最低点) / 最低点 × 100%
def calculate_recovery_amplitude(df):
    P_min = df['Close'].min()
    P_peak = df['Close'].max()
    return (P_peak - P_min) / P_min * 100


tickers = ['AAPL', 'AMZN', 'GOOG']
periods = {
    'dotcom': ('2000-01-01', '2002-12-31'),
    'gfc': ('2007-01-01', '2009-12-31'),
    'covid': ('2020-01-01', '2021-12-31'),
}


for ticker in ['AAPL', 'AMZN', 'GOOG']:
    print(f'\n{ticker}:')


    df = pd.read_csv(
            f'{ticker}.csv',
            parse_dates=['Date'],
            date_format='%d-%m-%Y'
    )
  #  print(f"{ticker} 最早的交易日：", df['Date'].min())

    for name, (start, end) in periods.items():
        mask = (df['Date'] >= start) & (df['Date'] <= end)
        df_period = df.loc[mask].copy()
        df_period['Date'] = df_period['Date'].dt.strftime('%d-%m-%Y')
        out_file = f'{ticker}_{name}.csv'
        df_period.to_csv(out_file, index=False)
        print(f' Generated: {out_file}')

        # 计算恢复幅度
        recovery_amplitude = calculate_recovery_amplitude(df_period)
        print(f'{name} recovery amplitude：{recovery_amplitude:.2f}%')

