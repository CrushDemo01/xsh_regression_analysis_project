import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm

# 读取数据
file_path = '中国自然增长率及其相关数据.csv'
df = pd.read_csv(file_path)

# 定义变量
Y = df['人口自然增长率（%）']
X = df[['国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']]

# 计算相关系数矩阵
corr_matrix = df[['人口自然增长率（%）', '国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']].corr()

print("\n相关系数矩阵：")
print(corr_matrix)

# 添加截距项（常数项 constant），这是回归分析的标准步骤
X_const = sm.add_constant(X)

# 建立 OLS 模型
model = sm.OLS(Y, X_const)
results = model.fit()

# 输出回归分析报告
print(results.summary())