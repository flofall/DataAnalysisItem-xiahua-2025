import pandas as pd
import os

def calculate_recovery_speed_and_mdd(
    df: pd.DataFrame,
    pre_window: int = 180  # days before trough to compute target price
) -> tuple:
    df = df.sort_values('Date').reset_index(drop=True)

    # 计算峰值、回撤
    df['Peak'] = df['Close'].cummax()
    df['Drawdown'] = (df['Close'] - df['Peak']) / df['Peak']
    mdd = abs(df['Drawdown'].min())

    # 找最大回撤点（谷底）和对应峰值
    trough_idx = df['Drawdown'].idxmin()
    trough_date = df.at[trough_idx, 'Date']

    # --- Modified: 计算目标价格为谷底前 pre_window 天的平均收盘价 ---
    start_pre = max(0, trough_idx - pre_window)
    target_price = df.loc[start_pre:trough_idx - 1, 'Close'].mean()
    # <<< End modification

    # 3. 从谷底之后寻找首次回升至目标价格的日期
    post_trough = df.loc[trough_idx:].copy()
    recover_mask = post_trough['Close'] >= target_price
    if not recover_mask.any():
        recovery_speed = None
    else:
        recovery_idx = recover_mask.idxmax()
        recovery_date = df.at[recovery_idx, 'Date']
        # --- Modified: 恢复速度以天数/365 计算年化恢复时间 ---
        days_to_recover = (recovery_date - trough_date).days
        recovery_speed = round(days_to_recover / 365, 3)
        # <<< End modification

    return recovery_speed, mdd


def main():
    tickers = ['AAPL', 'AMZN', 'GOOG']
    crises = ['dotcom', 'gfc', 'covid']

    results = []

    for ticker in tickers:
        for crisis in crises:
            file_path = f'{ticker}_{crisis}.csv'
            if not os.path.exists(file_path):
                print(f'文件缺失：{file_path}')
                continue

            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')

            # 计算恢复速度 和 MDD
            try:
                # --- Use modified function with pre_window=180 days ---
                speed, mdd = calculate_recovery_speed_and_mdd(df, pre_window=180)
                # <<< End modification call
            except Exception as e:
                print(f'{file_path} 处理失败: {e}')
                speed, mdd = None, None

            results.append({
                'Ticker': ticker,
                'Crisis': crisis,
                'RecoverySpeed': speed if speed is not None else 'Not Recovered',
                'MDD': round(mdd, 3) if mdd is not None else 'Error'
            })

    df_result = pd.DataFrame(results)
    print(df_result)
    df_result.to_csv('recovery_speed_mdd_result.csv', index=False)
    print("\n✅ 已保存 recovery_speed_mdd_result.csv")


if __name__ == '__main__':
    main()

