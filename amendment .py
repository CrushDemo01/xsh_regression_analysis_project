import pandas as pd
import statsmodels.api as sm

# 读取数据
file_path = '中国自然增长率及其相关数据.csv'
df = pd.read_csv(file_path)

# 定义变量
Y = df['人口自然增长率（%）']

# 定义三个自变量
X1 = df['国民总收入（亿元）']
X2 = df['居民消费价格指数增长率（%）']
X3 = df['人均GDP（元）']

# 存储结果列表
models_info = []

# 定义一个辅助函数来运行回归并提取信息
def run_simple_regression(x, y, name):
    X_const = sm.add_constant(x)
    model = sm.OLS(y, X_const).fit()
    return {
        '模型名称': name,
        'R方 (R-squared)': model.rsquared,
        '调整R方 (Adj. R-squared)': model.rsquared_adj,
        'F统计量': model.fvalue,
        'P值 (F统计量)': model.f_pvalue,
        '变量系数': model.params.iloc[1],
        'P值 (变量t检验)': model.pvalues.iloc[1]
    }

# 分别运行三个一元回归
models_info.append(run_simple_regression(X1, Y, '模型1: Y ~ X1 (国民总收入)'))
models_info.append(run_simple_regression(X2, Y, '模型2: Y ~ X2 (CPI增长率)'))
models_info.append(run_simple_regression(X3, Y, '模型3: Y ~ X3 (人均GDP)'))

# 转换为 DataFrame 展示
results_df = pd.DataFrame(models_info)

# 设置显示格式
pd.set_option('display.float_format', lambda x: '%.4f' % x)

print("三个一元回归模型的对比结果：")
print(results_df.T) # 转置以便阅读