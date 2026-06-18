import pandas as pd
import matplotlib.pyplot as plt

tickers = ['AAPL', 'AMZN', 'GOOG']

periods = {
    'dotcom': ('2000-01-01', '2002-12-31'),
    'gfc': ('2007-01-01', '2009-12-31'),
    'covid': ('2020-01-01', '2021-12-31'),
}

def process_data():
    for ticker in ['AAPL', 'AMZN', 'GOOG']:

        df = pd.read_csv(
            f'{ticker}.csv',
            parse_dates=['Date'],
            date_format='%d-%m-%Y'
        )

    for name, (start, end) in periods.items():
        mask = (df['Date'] >= start) & (df['Date'] <= end)
        df_period = df.loc[mask].copy()
        df_period['Date'] = df_period['Date'].dt.strftime('%d-%m-%Y')
        out_file = f'{ticker}_{name}.csv'
        df_period.to_csv(out_file, index=False)
        print(f'Generated：{out_file}')

# 1---计算MDD，侯爱芝
def calculate_mdd():
    """
    计算最大回撤（MDD），并输出每个时期的 MDD 结果
    """
    mdd_results = {}  # 用于存储每个 ticker 和时期的 MDD

    for ticker in tickers:
        for name, (start, end) in periods.items():
            # # 读取每个时期的数据
            df = pd.read_csv(f'{ticker}_{name}.csv', parse_dates=['Date'], date_format='%d-%m-%Y')
            # 如果数据为空，跳过计算
            if df.empty:
                print(f"[WARN]⚠️ {ticker} - {name} no data ，skip the calculation")
                continue
            # #保证date是datetime序列
            # df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')

            # 计算最大回撤（MDD）
            df['CumMax'] = df['Adjusted Close'].cummax()
            df['Drawdown'] = (df['Adjusted Close'] - df['CumMax']) / df['CumMax']
            mdd = abs(df['Drawdown'].min())

            # 更新 MDD 结果
            if ticker not in mdd_results:
                mdd_results[ticker] = {}
            mdd_results[ticker][name] = mdd

            # 绘制回撤曲线
            plt.figure(figsize=(10, 6))
            plt.plot(df['Date'], df['CumMax'], label='Cumulative Max', color='blue', linestyle='--', alpha=0.7)
            plt.plot(df['Date'], df['Adjusted Close'], label='Adjusted Close', color='black', alpha=0.8)
            plt.plot(df['Date'], df['Drawdown'], label='Drawdown', color='red', alpha=0.6)

            # 添加标题和标签
            plt.title(f"{ticker} - {name} Period Drawdown")
            plt.xlabel("Date")
            plt.ylabel("Price / Drawdown")
            plt.legend()

            # 显示图形
            plt.grid(True)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()


    # 输出汇总成表格
    print("\n ALL MDD Results：")
    mdd_df = pd.DataFrame(mdd_results).T  # 转置使 ticker 为行，period 为列
    mdd_df = mdd_df[periods.keys()]  # 按顺序排列列
    mdd_df = mdd_df.applymap(lambda x: f"{x:.2%}" if pd.notnull(x) else "-")  # 格式化为百分比

    print(mdd_df)

    # 保存为 CSV 文件
    mdd_df.to_csv('MDD_summary_table.csv', index=True)
    print("\n MDD_summary_table.csv")

    return mdd_results


process_data()
mdd_results = calculate_mdd()

