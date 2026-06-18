import pandas as pd
import statsmodels.api as sm
from statsmodels.iolib.summary2 import summary_col
import warnings
import numpy as np


# —— 1. 数据加载与清洗 ——
def load_data():
    try:
        df = pd.read_csv('summary.csv', encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv('summary.csv', encoding='gbk')

    # 关键字段清洗
    df['Recovery Speed'] = pd.to_numeric(df['Recovery Speed'], errors='coerce')
    df['Recovery Amplitude'] = (
            df['Recovery Amplitude'].str.replace('%', '', regex=False)
            .replace({'nan': None, '': None}).pipe(pd.to_numeric, errors='coerce') / 100
    )
    df['VROC_Mean'] = df[['VROC_5_Mean', 'VROC_10_Mean', 'VROC_20_Mean']].mean(axis=1)
    numeric_cols = ['Volatility', 'CAR']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df.dropna(subset=['CAR']).reset_index(drop=True)


# —— 2. 智能特征工程 ——
def smart_feature_engineering(df):
    # 自动合并低频类别 (<10%样本量)
    def merge_low_freq(col, threshold=0.1):
        counts = col.value_counts(normalize=True)
        mask = counts < threshold
        return col.where(~col.isin(counts[mask].index), 'Other')

    df['Company'] = merge_low_freq(df['Company'])
    df['Period'] = merge_low_freq(df['Period'])

    # 动态生成哑变量
    dummies = pd.get_dummies(
        df[['Company', 'Period']],
        prefix=['C', 'P'],
        drop_first=True,
        dummy_na=False
    )

    # 合并核心特征
    features = pd.concat([
        df[['Recovery Speed', 'Recovery Amplitude', 'Volatility', 'VROC_Mean']],
        dummies
    ], axis=1)

    # 填补缺失值（分类型用众数，数值型用中位数）
    for col in features:
        if features[col].dtype == 'object':
            fill_val = features[col].mode()[0]
        else:
            fill_val = features[col].median()
        features[col] = features[col].fillna(fill_val)

    return features


# —— 3. 自适应回归模型 ——
def adaptive_regression(features, target):
    X = sm.add_constant(features)
    y = target

    # 逐步删除高p值特征直到满足n >= k+1
    while True:
        if len(y) >= X.shape[1] + 1:
            break

        # 临时用岭回归计算特征重要性
        from sklearn.linear_model import Ridge
        ridge = Ridge(alpha=1.0).fit(X, y)
        coefs = pd.Series(ridge.coef_, index=X.columns)

        # 删除最不重要特征（排除截距项）
        to_drop = coefs.abs().nsmallest(1).index[0]
        if to_drop == 'const':
            to_drop = coefs.abs().nsmallest(2).index[1]
        print(f"⚠️ 自动删除特征: {to_drop} (当前样本={len(y)}, 需要至少{X.shape[1] + 1})")
        X = X.drop(columns=to_drop)

    # 最终用OLS回归
    ols_model = sm.OLS(y, X).fit()
    return ols_model


# —— 主程序 ——
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)

    # 数据准备
    df = load_data()
    features = smart_feature_engineering(df)
    print(f"初始特征维度: {features.shape[1]}列")

    # 执行自适应回归
    model = adaptive_regression(features, df['CAR'])

    # 结果输出
    print("\n最终模型摘要：")
    print(summary_col([model], stars=True, float_format='%.3f'))

    results = pd.DataFrame({
        'coef': model.params.round(4),
        'pval': model.pvalues.round(4)
    }).sort_values('pval')

    print("\n显著性特征排序：")
    print(results[results['pval'] < 0.1])
    results.to_csv('smart_regression_results.csv')