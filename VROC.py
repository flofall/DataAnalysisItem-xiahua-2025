import os
import pandas as pd

# ----- 配置区：无需绝对路径，文件与脚本同目录 -----
# 股票成交量文件列表（确保 AAPL.csv、AMZN.csv、GOOG.csv 与脚本在同一目录）
STOCK_FILES = {
    'AAPL': 'AAPL.csv',
    'AMZN': 'AMZN.csv',
    'GOOG': 'GOOG.csv'
}

# 分析时间段
PERIODS = {
    'Dot-com Bubble (2000–2002)': ('2000-01-01', '2002-12-31'),
    'Global Financial Crisis (2007–2009)': ('2007-01-01', '2009-12-31'),
    'COVID-19 Pandemic (2020–2021)': ('2020-01-01', '2021-12-31')
}

# 计算 VROC 的窗口（交易日数）
VROC_WINDOWS = [5, 10, 20]

# 输出目录（相对路径），可修改为 False 禁用
enable_output = True
OUTPUT_FOLDER = 'vroc_output'
if enable_output:
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# —— 数据加载 ——
def load_volume(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    # 显式转换 'Date' 列为 datetime 类型，无法解析的值将被设置为 NaT
    df['Date'] = pd.to_datetime(
            df['Date'],
            format = '%d-%m-%Y',
            dayfirst = True,  # 明确按日-月-年解析&#8203;:contentReference[oaicite:0]{index=0}
            errors = 'coerce'
            )
    df.sort_values('Date', inplace=True)
    return df[['Date', 'Volume']]

# —— 计算 VROC ——
def calculate_vroc(df: pd.DataFrame, n: int) -> pd.DataFrame:
    col = f'VROC_{n}'
    df[col] = (df['Volume'] - df['Volume'].shift(n)) / df['Volume'].shift(n) * 100
    return df

# —— 筛选时间区段 & 清理 NaN ——
def slice_and_clean(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (df['Date'] >= pd.to_datetime(start)) & (df['Date'] <= pd.to_datetime(end))
    df_period = df.loc[mask].copy()
    # 丢掉前 n 行导致的空值
    vroc_cols = [f'VROC_{n}' for n in VROC_WINDOWS]
    return df_period.dropna(subset=vroc_cols)

# —— 主程序 ——
def main():
    summary = []  # 新增：存放公司×时期的汇总
    for period_name, (start, end) in PERIODS.items():
        print(f"\n=== 区间：{period_name} ({start} 至 {end}) ===")
        for symbol, path in STOCK_FILES.items():
            # 1. 加载成交量数据
            df = load_volume(path)
            # 2. 计算各窗口 VROC
            for n in VROC_WINDOWS:
                df = calculate_vroc(df, n)
            # 3. 筛选并清理
            df_period = slice_and_clean(df, start, end)
            # 4. 输出
            if enable_output:
                out_name = f"{symbol}_{period_name.replace(' ', '_').replace(':', '')}_VROC.csv"
                df_period.to_csv(os.path.join(OUTPUT_FOLDER, out_name), index=False)
                print(f"{symbol} VROC 日度数据已保存：{out_name}")
                # 5. 汇总期内均值
            means = df_period[[f'VROC_{n}' for n in VROC_WINDOWS]].mean()
            summary.append({
                'Ticker': symbol,
                'Period': period_name,
                **{f'VROC_{n}_Mean': means[f'VROC_{n}'] for n in VROC_WINDOWS}
            })
        # 6. 输出汇总表
        df_summary = pd.DataFrame(summary)
        if enable_output:
            summary_file = os.path.join(OUTPUT_FOLDER, 'vroc_summary.csv')
            df_summary.to_csv(summary_file, index=False)
            print(f"\n✅ 已保存 VROC 汇总表：{summary_file}")
        else:
            print("\nVROC 汇总计算完毕：")
            print(df_summary)

if __name__ == '__main__':
    main()
