import pandas as pd
import statsmodels.api as sm

# 读取数据
file_path = '中国自然增长率及其相关数据.csv'
df = pd.read_csv(file_path)

# 定义变量
Y = df['人口自然增长率（%）']
X1 = df['国民总收入（亿元）']
X2 = df['居民消费价格指数增长率（%）']
X3 = df['人均GDP（元）']

# 存储结果列表
models_info = []

# 定义辅助函数
def run_regression(X_subset, y, name):
    X_const = sm.add_constant(X_subset)
    model = sm.OLS(y, X_const).fit()
    
    # 提取系数和P值
    params = model.params
    pvalues = model.pvalues
    
    # 构建系数和P值的字符串表示
    coef_str = []
    for col in X_subset.columns:
        coef = params[col]
        pval = pvalues[col]
        sig = ""
        if pval < 0.01: sig = "***"
        elif pval < 0.05: sig = "**"
        elif pval < 0.1: sig = "*"
        coef_str.append(f"{col}: {coef:.4f} ({pval:.3f}{sig})")
        
    return {
        '模型名称': name,
        'R方 (R-squared)': model.rsquared,
        '调整R方 (Adj. R-squared)': model.rsquared_adj,
        'AIC': model.aic,
        '变量系数与显著性(P值)': " | ".join(coef_str)
    }

# 1. 尝试引入 X1 (国民总收入)
X_model_A = pd.DataFrame({'人均GDP（元）': X3, '国民总收入（亿元）': X1})
models_info.append(run_regression(X_model_A, Y, '模型 A: 人均GDP + 国民总收入'))

# 2. 尝试引入 X2 (CPI增长率)
X_model_B = pd.DataFrame({'人均GDP（元）': X3, '居民消费价格指数增长率（%）': X2})
models_info.append(run_regression(X_model_B, Y, '模型 B: 人均GDP + CPI增长率'))

# 转换为 DataFrame 展示
results_df = pd.DataFrame(models_info)
pd.set_option('display.max_colwidth', None) # 确保显示完整
print("逐步回归第二步：引入第二个变量的对比结果")
print(results_df.T)
print("\n注：*** p<0.01, ** p<0.05, * p<0.1")