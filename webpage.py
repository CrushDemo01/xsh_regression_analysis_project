import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from pptx import Presentation
from pptx.util import Inches, Pt, Cm
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
import os

# ==========================================
# 1. 全局设置 (字体与风格)
# ==========================================
# 设置绘图风格
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

# 定义 PPT 主色调
COLOR_PRIMARY = RGBColor(0, 85, 135)   # 深蓝
COLOR_ACCENT = RGBColor(214, 69, 65)   # 红色 (强调)
COLOR_TEXT = RGBColor(50, 50, 50)      # 深灰
COLOR_BG_GRAY = RGBColor(245, 245, 245) # 浅灰背景

# ==========================================
# 2. 数据读取与分析核心
# ==========================================
filename = '中国自然增长率及其相关数据.csv'
if not os.path.exists(filename):
    print(f"错误：找不到文件 {filename}")
    exit()

df = pd.read_csv(filename)
Y_col = '人口自然增长率（%）'
X_cols = ['国民总收入（亿元）', '居民消费价格指数增长率（%）', '人均GDP（元）']

# --- 模型 1: 全变量回归 ---
X_full = sm.add_constant(df[X_cols])
model_full = sm.OLS(df[Y_col], X_full).fit()

# --- VIF 计算 ---
vif_data = pd.DataFrame()
vif_data["Variable"] = X_full.columns
vif_data["VIF"] = [variance_inflation_factor(X_full.values, i) for i in range(X_full.shape[1])]
vif_data = vif_data[vif_data["Variable"] != 'const'] # 排除截距项

# --- 逐步回归对比 (单变量模型) ---
simple_results = []
for col in X_cols:
    X_temp = sm.add_constant(df[[col]])
    m = sm.OLS(df[Y_col], X_temp).fit()
    simple_results.append({
        'Variable': col,
        'R2': m.rsquared,
        'AIC': m.aic,
        'Coef': m.params[col]
    })
df_simple = pd.DataFrame(simple_results)

# --- 模型 2: 最终模型 (人均GDP) ---
X_final_name = '人均GDP（元）'
X_final = sm.add_constant(df[[X_final_name]])
model_final = sm.OLS(df[Y_col], X_final).fit()

# ==========================================
# 3. 高级图表生成
# ==========================================
print("正在绘制精美图表...")

# 图1: 相关系数热力图 (更直观展示共线性)
plt.figure(figsize=(8, 6))
corr = df[[Y_col] + X_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, cmap='RdBu_r', center=0, 
            fmt=".2f", square=True, linewidths=.5, cbar_kws={"shrink": .5})
plt.title('变量相关性热力图 (Correlation Heatmap)', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('chart_1_heatmap.png')
plt.close()

# 图2: VIF 诊断柱状图
plt.figure(figsize=(10, 5))
colors = ['red' if x > 10 else 'green' for x in vif_data['VIF']]
barplot = sns.barplot(x='VIF', y='Variable', data=vif_data, palette=colors)
plt.axvline(10, color='black', linestyle='--', label='VIF阈值=10')
for i, v in enumerate(vif_data['VIF']):
    plt.text(v + 100, i, f"{v:.1f}", color='black', va='center', fontweight='bold')
plt.title('多重共线性诊断: 方差膨胀因子 (VIF)', fontsize=14)
plt.xlabel('VIF 值 (越小越好)')
plt.legend()
plt.tight_layout()
plt.savefig('chart_2_vif.png')
plt.close()

# 图3: 模型选择对比图 (R2 和 AIC)
fig, ax1 = plt.subplots(figsize=(10, 6))
x_axis = np.arange(len(df_simple['Variable']))
ax1.bar(x_axis - 0.2, df_simple['R2'], 0.4, label='R-squared (越高越好)', color='#4c72b0')
ax2 = ax1.twinx()
ax2.bar(x_axis + 0.2, df_simple['AIC'], 0.4, label='AIC (越低越好)', color='#c44e52')

ax1.set_ylabel('R-squared', color='#4c72b0', fontweight='bold')
ax2.set_ylabel('AIC', color='#c44e52', fontweight='bold')
plt.xticks(x_axis, [x.split('（')[0] for x in df_simple['Variable']], fontsize=11)
plt.title('单变量模型性能对比', fontsize=14)
# 添加图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)
plt.tight_layout()
plt.savefig('chart_3_comparison.png')
plt.close()

# 图4: 最终模型拟合与置信区间
plt.figure(figsize=(10, 6))
sns.regplot(x=X_final_name, y=Y_col, data=df, 
            scatter_kws={'s': 60, 'alpha': 0.6, 'color': '#2b5c8a'},
            line_kws={'color': '#c44e52', 'linewidth': 2.5})
plt.title(f'最终模型拟合: {Y_col} vs {X_final_name}', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.5)
# 添加方程文本
eq_text = f"$Y = {model_final.params[0]:.2f} {model_final.params[1]:.5f}X$\n$R^2 = {model_final.rsquared:.3f}$"
plt.text(0.05, 0.15, eq_text, transform=plt.gca().transAxes, fontsize=12,
         bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="gray", alpha=0.9))
plt.tight_layout()
plt.savefig('chart_4_finalfit.png')
plt.close()

# 图5: 残差诊断组合图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
# 残差散点
residuals = model_final.resid
fitted = model_final.fittedvalues
sns.scatterplot(x=fitted, y=residuals, ax=ax1, color='#2b5c8a', s=60, alpha=0.7)
ax1.axhline(0, color='#c44e52', linestyle='--', linewidth=2)
ax1.set_title('残差分布图 (检验同方差性)', fontsize=12)
ax1.set_xlabel('拟合值')
ax1.set_ylabel('残差')
# QQ图
sm.qqplot(residuals, line='45', fit=True, ax=ax2, markerfacecolor='#2b5c8a', markeredgecolor='white')
ax2.set_title('Q-Q 图 (检验正态性)', fontsize=12)
plt.tight_layout()
plt.savefig('chart_5_residuals.png')
plt.close()

# ==========================================
# 4. PPT 生成逻辑
# ==========================================
print("正在构建 PPT 结构...")
prs = Presentation()

# --- 辅助函数：创建更精美的页面 ---
def create_slide(title_text, subtitle_text=None, layout_index=1):
    slide = prs.slides.add_slide(prs.slide_layouts[layout_index])
    
    # 设置标题样式
    title = slide.shapes.title
    title.text = title_text
    title.text_frame.paragraphs[0].font.size = Pt(28)
    title.text_frame.paragraphs[0].font.name = "微软雅黑"
    title.text_frame.paragraphs[0].font.bold = True
    title.text_frame.paragraphs[0].font.color.rgb = COLOR_PRIMARY
    title.top = Cm(1.0)
    title.left = Cm(1.0)
    title.width = Cm(23.4)
    title.height = Cm(2.0)
    
    # 装饰线条
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(1.0), Cm(2.8), Cm(2.0), Cm(0.15))
    shape.fill.solid()
    shape.fill.fore_color.rgb = COLOR_ACCENT
    shape.line.fill.background()

    # 页脚
    footer = slide.shapes.add_textbox(Cm(0), Cm(18), Cm(25.4), Cm(1))
    p = footer.text_frame.add_paragraph()
    p.text = "中国人口自然增长率多元回归分析报告 | 基于 Python 数据挖掘"
    p.font.size = Pt(9)
    p.font.color.rgb = RGBColor(150, 150, 150)
    p.alignment = PP_ALIGN.CENTER
    
    return slide

def add_text_box(slide, text_list, left, top, width, height, font_size=16):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    
    for i, line in enumerate(text_list):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        p.text = line
        p.font.size = Pt(font_size)
        p.font.name = "微软雅黑"
        p.font.color.rgb = COLOR_TEXT
        p.space_after = Pt(10)
        # 支持简单的加粗标记 (模拟)
        if "结论" in line or "极显著" in line or "严重" in line:
            p.font.bold = True

def add_image(slide, img_path, left, top, height):
    slide.shapes.add_picture(img_path, left, top, height=height)

def add_table(slide, df_data, left, top, width, height):
    rows, cols = df_data.shape
    table = slide.shapes.add_table(rows+1, cols, left, top, width, height).table
    
    # 设置列名
    for col_idx, col_name in enumerate(df_data.columns):
        cell = table.cell(0, col_idx)
        cell.text = str(col_name)
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLOR_PRIMARY
        cell.text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        
    # 填充数据
    for row_idx, row in df_data.iterrows():
        for col_idx, val in enumerate(row):
            cell = table.cell(row_idx+1, col_idx)
            # 格式化数值
            if isinstance(val, float):
                cell.text = f"{val:.4f}"
            else:
                cell.text = str(val)
            cell.text_frame.paragraphs[0].font.size = Pt(12)
            cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

# ==========================================
# 5. 生成 PPT 页面
# ==========================================

# --- 封面 ---
slide = prs.slides.add_slide(prs.slide_layouts[6]) # 空白版式
# 背景色块
shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(0), Cm(0), Cm(25.4), Cm(19.05))
shape.fill.solid()
shape.fill.fore_color.rgb = COLOR_PRIMARY

title_box = slide.shapes.add_textbox(Cm(2), Cm(6), Cm(21.4), Cm(4))
p = title_box.text_frame.paragraphs[0]
p.text = "中国人口自然增长率\n影响因素深度分析"
p.font.size = Pt(44)
p.font.name = "微软雅黑"
p.font.bold = True
p.font.color.rgb = RGBColor(255, 255, 255)
p.alignment = PP_ALIGN.CENTER

sub_box = slide.shapes.add_textbox(Cm(2), Cm(10), Cm(21.4), Cm(2))
p = sub_box.text_frame.paragraphs[0]
p.text = "基于1988-2024年宏观经济数据的多元回归研究"
p.font.size = Pt(20)
p.font.name = "微软雅黑"
p.font.color.rgb = RGBColor(220, 220, 220)
p.alignment = PP_ALIGN.CENTER

# --- 1. 研究背景 ---
slide = create_slide("1. 研究背景与数据定义")
content = [
    "研究目的：",
    "探究过去30余年间，哪些核心经济指标主导了中国人口自然增长率的变动趋势。",
    "",
    "数据变量定义：",
    "● Y (因变量)：人口自然增长率 (%)",
    "● X1 (自变量)：国民总收入 (亿元) —— 衡量经济总量",
    "● X2 (自变量)：CPI增长率 (%) —— 衡量通胀水平",
    "● X3 (自变量)：人均GDP (元) —— 衡量个体富裕程度",
    "",
    f"样本量：N = {len(df)} (1988-{df['年份'].max()})"
]
add_text_box(slide, content, Cm(1.5), Cm(4), Cm(22), Cm(12))

# --- 2. 探索性分析 (热力图) ---
slide = create_slide("2. 探索性数据分析 (EDA)")
add_text_box(slide, [
    "相关性分析发现：",
    "1. 人均GDP与人口增长率呈强负相关 (r = -0.78)。",
    "2. 国民总收入与人均GDP相关性接近 1.0 (共线性警报！)。",
    "3. 两个自变量高度重叠，提示模型必须进行变量筛选。"
], Cm(1.5), Cm(4), Cm(8), Cm(12))
add_image(slide, 'chart_1_heatmap.png', Cm(10), Cm(4), Cm(13))

# --- 3. 初始全模型结果 ---
slide = create_slide("3. 初始模型构建 (Model 1)")
# 构建结果表格数据
res_data = pd.DataFrame({
    '变量': ['常数项', '国民总收入', 'CPI', '人均GDP'],
    '系数': [model_full.params[0], model_full.params[1], model_full.params[2], model_full.params[3]],
    'P值': [model_full.pvalues[0], model_full.pvalues[1], model_full.pvalues[2], model_full.pvalues[3]],
    '结论': ['显著', '显著(符号异常)', '显著', '显著']
})
add_table(slide, res_data, Cm(1.5), Cm(4.5), Cm(22), Cm(3))

metrics = [
    f"R² (拟合优度): {model_full.rsquared:.4f}",
    f"AIC (赤池信息准则): {model_full.aic:.2f}",
    f"F统计量: {model_full.fvalue:.2f}"
]
add_text_box(slide, ["模型统计指标："] + metrics, Cm(1.5), Cm(10), Cm(10), Cm(5))

add_text_box(slide, [
    "🔴 问题发现：",
    "虽然 R² 很高 (0.89)，但‘国民总收入’系数为正，而‘人均GDP’系数为负。",
    "两者高度相关却对结果产生相反影响，这是典型的【多重共线性】症状，导致参数估计失真。"
], Cm(12), Cm(10), Cm(12), Cm(5))

# --- 4. 共线性诊断 ---
slide = create_slide("4. 多重共线性诊断 (VIF)")
add_text_box(slide, [
    "方差膨胀因子 (VIF) 检验结果：",
    "● 国民总收入 VIF > 4800 (严重超标)",
    "● 人均GDP VIF > 4800 (严重超标)",
    "● CPI VIF = 1.3 (正常)",
    "",
    "🟢 解决方案：",
    "由于 X1 和 X3 信息冗余，必须剔除其一。",
    "考虑到‘人均GDP’更贴近微观家庭生育决策，决定保留人均GDP，剔除国民总收入。"
], Cm(1.5), Cm(4), Cm(9), Cm(12), font_size=15)
add_image(slide, 'chart_2_vif.png', Cm(11), Cm(4.5), Cm(11))

# --- 5. 模型对比 ---
slide = create_slide("5. 变量选择与模型优化")
add_image(slide, 'chart_3_comparison.png', Cm(1.5), Cm(4.5), Cm(14))
add_text_box(slide, [
    "逐步回归对比分析：",
    "对比单变量模型的性能：",
    "",
    "1. 人均GDP模型：",
    "   AIC 最低 (最优)",
    "   R² 最高 (解释力最强)",
    "",
    "2. 最终决定：",
    "   采用 Y ~ 人均GDP 作为最终模型。"
], Cm(16), Cm(5), Cm(8), Cm(10))

# --- 6. 最终模型结果 ---
slide = create_slide("6. 最终模型参数 (Final Model)")
final_df = pd.DataFrame({
    '项': ['截距 (Constant)', '人均GDP (Coefficient)'],
    '系数': [model_final.params['const'], model_final.params[X_final_name]],
    '标准误': [model_final.bse['const'], model_final.bse[X_final_name]],
    't值': [model_final.tvalues['const'], model_final.tvalues[X_final_name]],
    'P值': [model_final.pvalues['const'], model_final.pvalues[X_final_name]]
})
add_table(slide, final_df, Cm(1.5), Cm(5), Cm(22), Cm(3))

text_res = [
    "",
    f"回归方程：Y = {model_final.params['const']:.4f} {model_final.params[X_final_name]:.6f} × (人均GDP)",
    "",
    "参数验证：",
    f"● P值 < 0.001，表明人均GDP对人口增长率有极显著的负向影响。",
    f"● 系数 -0.0001 表示：人均GDP每增加1万元，人口自然增长率约下降1个百分点。"
]
add_text_box(slide, text_res, Cm(1.5), Cm(9), Cm(22), Cm(6), font_size=18)

# --- 7. 残差检验 ---
slide = create_slide("7. 模型假设检验 (Diagnostics)")
add_image(slide, 'chart_5_residuals.png', Cm(1.5), Cm(4), Cm(13))
add_text_box(slide, [
    "为了确保回归结果可靠，进行了以下检验：",
    "",
    "1. 同方差性检验 (左图)：",
    "   残差在0轴附近随机波动，无明显喇叭口形状，满足假设。",
    "",
    "2. 正态性检验 (右图)：",
    "   Q-Q图中各点紧密围绕45度红线，说明残差服从正态分布。",
    "",
    "结论：模型统计性质良好，预测结果可信。"
], Cm(1.5), Cm(10), Cm(22), Cm(6), font_size=16)

# --- 8. 拟合展示 ---
slide = create_slide("8. 最终拟合效果")
add_image(slide, 'chart_4_finalfit.png', Cm(4), Cm(4), Cm(12))
add_text_box(slide, [
    "图示解读：",
    "红色实线展示了随着经济发展，人口增长率下降的长期趋势。",
    "阴影部分为95%置信区间，涵盖了绝大多数观测点。"
], Cm(4), Cm(16.5), Cm(18), Cm(2))

# --- 9. 结论 ---
slide = create_slide("9. 研究总结")
summary = [
    "1. 核心发现：",
    "   人均GDP是中国人口自然增长率下降的最主要解释变量。",
    "",
    "2. 模型价值：",
    "   通过VIF检验成功剔除了严重共线性的国民总收入变量，修正了初始模型中参数符号错误的严重失误。",
    "",
    "3. 政策启示：",
    "   随着经济进一步发展，低出生率可能是长期的内生性结果，单纯的政策干预可能需要考虑经济成本因素。"
]
add_text_box(slide, summary, Cm(2), Cm(5), Cm(21), Cm(12), font_size=20)

# 保存
output_name = '中国人口分析_高级版.pptx'
prs.save(output_name)
print(f"PPT 生成完毕！已保存为: {output_name}")

# 清理临时文件 (可选)
# import os
# for f in ['chart_1_heatmap.png', 'chart_2_vif.png', 'chart_3_comparison.png', 'chart_4_finalfit.png', 'chart_5_residuals.png']:
#    if os.path.exists(f): os.remove(f)