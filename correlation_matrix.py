import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. 读取数据
file_path = '中国自然增长率及其相关数据.csv'

try:
    df = pd.read_csv(file_path)
    print("数据读取成功！")
except FileNotFoundError:
    print(f"错误：未找到文件 {file_path}，请确保文件在当前目录下。")
    exit()

# 2. 设置中文字体 (防止绘图时中文显示为方框)
# 依次尝试常见的中文字体，适配 Windows, Mac, Linux
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei', 'Heiti TC', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题

# 3. 选取需要分析的变量
# 根据您的研究，我们关注以下四个变量
target_columns = [
    '人口自然增长率（%）', 
    '国民总收入（亿元）', 
    '居民消费价格指数增长率（%）', 
    '人均GDP（元）'
]

# 检查列名是否存在于数据中
if not set(target_columns).issubset(df.columns):
    print("错误：数据集中缺少指定的列。请检查 CSV 文件的表头。")
    print("CSV中的列名:", df.columns.tolist())
else:
    # 4. 计算皮尔逊相关系数矩阵
    correlation_matrix = df[target_columns].corr(method='pearson')

    # 在控制台打印数值矩阵
    print("\n---------- 皮尔逊相关系数矩阵 ----------")
    print(correlation_matrix)
    print("----------------------------------------")

    # 5. 绘制相关性热力图 (Heatmap)
    plt.figure(figsize=(10, 8))
    
    sns.heatmap(correlation_matrix, 
                annot=True,      # 在格子中显示数值
                fmt=".3f",       # 数值保留3位小数
                cmap='RdBu_r',   # 颜色映射：红蓝 (红色表示正相关，蓝色表示负相关)
                center=0,        # 颜色中心设为0
                vmin=-1, vmax=1, # 设置颜色条范围为 -1 到 1
                square=True,     # 让每个格子成正方形
                linewidths=1,    # 格子间距
                cbar_kws={"shrink": .8}) # 颜色条大小

    plt.title('变量间皮尔逊相关系数矩阵\n(Pearson Correlation Matrix)', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=11) # X轴标签旋转
    plt.yticks(rotation=0, fontsize=11)
    
    # 保存图片
    plt.tight_layout()
    plt.savefig('pearson_correlation_heatmap.png', dpi=300)
    print("\n图表已保存为: pearson_correlation_heatmap.png")
    
    # 显示图表
    plt.show()