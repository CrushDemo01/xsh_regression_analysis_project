import pandas as pd
import statsmodels.api as sm

# 读取数据
file_path = '中国自然增长率及其相关数据.csv'
df = pd.read_csv(file_path)

# 定义最终模型的变量
Y = df['人口自然增长率（%）']
X = df['人均GDP（元）']

# 添加截距项
X_const = sm.add_constant(X)

# 建立最终 OLS 模型
final_model = sm.OLS(Y, X_const).fit()

# 提取关键信息
intercept = final_model.params['const']
coef = final_model.params['人均GDP（元）']
r_squared = final_model.rsquared
p_value = final_model.pvalues['人均GDP（元）']
f_stat = final_model.fvalue

# 输出结果
print("========== 最终回归模型结果 ==========")
print(f"截距 (Constant): {intercept:.4f}")
print(f"回归系数 (Coefficient): {coef:.8f}") # 保留更多小数位因为数值很小
print(f"R方 (R-squared): {r_squared:.4f}")
print(f"P值 (P-value): {p_value:.4e}")
print(f"F统计量 (F-statistic): {f_stat:.4f}")
print("======================================")

# 生成方程字符串
equation = f"Y = {intercept:.4f} {coef:.8f} * X"
print(f"\n最终回归方程: {equation}")