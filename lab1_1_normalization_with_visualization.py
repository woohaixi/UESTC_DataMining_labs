import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import MinMaxScaler
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: 加载数据
print("Step 1. 加载数据...")
arff_path = 'input/iris.arff'
if not os.path.exists(arff_path):
    raise FileNotFoundError(f"找不到文件: {arff_path}")

data, meta = arff.loadarff(arff_path)
df = pd.DataFrame(data)
print(f"加载成功: {len(df)} 实例, {len(meta._attributes)} 属性")

# Step 1.5: 计算原始数据的均值和标准差
print("\nStep 1.5. 计算原始数据的统计信息...")
numeric_attrs = ['sepallength', 'sepalwidth', 'petallength', 'petalwidth']

print("原始数据的均值和标准差:")
print("属性\t\t均值\t\t标准差")
print("-" * 40)
for col in numeric_attrs:
    mean_val = df[col].mean()
    std_val = df[col].std()
    print(f"{col:<15}\t{mean_val:.4f}\t\t{std_val:.4f}")

# Step 2: 归一化 (用sklearn MinMaxScaler，等价Weka Normalize)
print("\nStep 2. 归一化...")
scaler = MinMaxScaler()  # 默认[0,1]
df[numeric_attrs] = scaler.fit_transform(df[numeric_attrs])  # 一行应用

for col in numeric_attrs:
    print(f"{col}: 范围 [0,1] (原min={df[col].min():.1f} -> 0, 原max={df[col].max():.1f} -> 1)")

# Step 2.5: 计算归一化后的均值和标准差
print("\nStep 2.5. 计算归一化后的统计信息...")
print("归一化后的均值和标准差:")
print("属性\t\t均值\t\t标准差")
print("-" * 40)
for col in numeric_attrs:
    mean_val = df[col].mean()
    std_val = df[col].std()
    print(f"{col:<15}\t{mean_val:.4f}\t\t{std_val:.4f}")

# Step 3: 显示 (不变)
print("\nStep 3. 显示归一化后的数据 (前几个)...")
print("------- 属性 -------")
for attr in meta._attributes.values():
    print(attr.name)

print("------- 实例 (前5个) -------")
num_instances_to_show = 5
for i in range(min(num_instances_to_show, len(df))):
    instance = df.iloc[i]
    nums_str = ','.join([f"{val:.6g}" for val in instance[numeric_attrs]])
    cls = instance['class'].decode('utf-8') if isinstance(instance['class'], bytes) else str(instance['class'])
    print(f"{nums_str},{cls}")

print("---------------------")

# Step 4: 保存到 output/lab1_1
print("\nStep 4. 保存到 output/lab1_1 ...")
output_dir = 'output/lab1_1'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
output_path = os.path.join(output_dir, 'iris.norm_by_package.arff')

header = []
with open(arff_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for line in lines:
        if line.strip().startswith('@DATA'):
            break
        header.append(line)

with open(output_path, 'w', encoding='utf-8') as f:
    f.writelines(header)
    f.write('@DATA\n')
    for idx, row in df.iterrows():
        nums = ','.join([str(val) for val in row[numeric_attrs]])
        cls = row['class'].decode('utf-8') if isinstance(row['class'], bytes) else str(row['class'])
        f.write(f"{nums},{cls}\n")

print(f"保存成功: {output_path}")

# Step 5: 数据可视化 (仿MATLAB hist/scatter)
print("\nStep 5. 数据可视化...")
# 准备class标签 (decode bytes)
df['class_str'] = df['class'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x))

# 1. 直方图 (hist): 每个特征的分布
plt.figure(figsize=(12, 8))
for i, col in enumerate(numeric_attrs, 1):
    plt.subplot(2, 2, i)
    for cls in df['class_str'].unique():
        subset = df[df['class_str'] == cls][col]
        plt.hist(subset, bins=10, alpha=0.7, label=cls)
    plt.title(f'Histogram of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.legend()
plt.tight_layout()
histogram_path = os.path.join(output_dir, 'iris_histograms.png')
plt.savefig(histogram_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"直方图保存: {histogram_path}")

# 2. 散点图 (scatter): 特征对 (sepallength vs sepalwidth, petallength vs petalwidth)
plt.figure(figsize=(12, 5))
# 散点1: sepal vs sepal
plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='sepallength', y='sepalwidth', hue='class_str', palette='Set1')
plt.title('Scatter: Sepal Length vs Width')

# 散点2: petal vs petal
plt.subplot(1, 2, 2)
sns.scatterplot(data=df, x='petallength', y='petalwidth', hue='class_str', palette='Set1')
plt.title('Scatter: Petal Length vs Width')
plt.tight_layout()
scatter_path = os.path.join(output_dir, 'iris_scatterplots.png')
plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"散点图保存: {scatter_path}")

# Step 6: 保存归一化后的数据统计信息
print("\nStep 6. 保存统计信息...")
stats_path = os.path.join(output_dir, 'normalization_stats.txt')
with open(stats_path, 'w', encoding='utf-8') as f:
    f.write("=== 归一化统计信息 ===\n")
    f.write(f"数据集: iris\n")
    f.write(f"归一化方法: MinMaxScaler [0,1]\n")
    f.write(f"数值属性数量: {len(numeric_attrs)}\n")
    f.write(f"实例数量: {len(df)}\n\n")

    f.write("原始数据的统计信息:\n")
    f.write("属性\t\t均值\t\t标准差\n")
    f.write("-" * 50 + "\n")
    # 重新计算原始数据的统计信息（因为数据已经被归一化了）
    original_data, _ = arff.loadarff(arff_path)
    original_df = pd.DataFrame(original_data)
    for col in numeric_attrs:
        mean_val = original_df[col].mean()
        std_val = original_df[col].std()
        f.write(f"{col:<15}\t{mean_val:.6f}\t{std_val:.6f}\n")

    f.write("\n归一化后的统计信息:\n")
    f.write("属性\t\t均值\t\t标准差\n")
    f.write("-" * 50 + "\n")
    for col in numeric_attrs:
        mean_val = df[col].mean()
        std_val = df[col].std()
        f.write(f"{col:<15}\t{mean_val:.6f}\t{std_val:.6f}\n")

    f.write(f"\n各属性归一化范围:\n")
    for col in numeric_attrs:
        f.write(f"- {col}: [{df[col].min():.6f}, {df[col].max():.6f}]\n")

    f.write(f"\n分类分布:\n")
    class_counts = df['class_str'].value_counts()
    for cls, count in class_counts.items():
        f.write(f"- {cls}: {count} 个实例\n")

print(f"统计信息保存: {stats_path}")

# Step 7: 保存处理后的数据为CSV格式（便于其他分析）
csv_path = os.path.join(output_dir, 'iris_normalized.csv')
df.to_csv(csv_path, index=False)
print(f"CSV格式保存: {csv_path}")

# 额外：创建一个详细的统计摘要
print("\n创建详细统计摘要...")
stats_summary = df[numeric_attrs].describe()
stats_summary.loc['variance'] = df[numeric_attrs].var()
print("\n归一化数据的详细统计摘要:")
print(stats_summary)

# 保存详细统计摘要到CSV
stats_csv_path = os.path.join(output_dir, 'detailed_statistics.csv')
stats_summary.to_csv(stats_csv_path)
print(f"详细统计摘要保存: {stats_csv_path}")

print("\n" + "=" * 50)
print("Congratulations! 所有结果已保存到 output/lab1_1 目录")
print("=" * 50)
print("生成的文件:")
print(f"  - iris.norm_by_package.arff (ARFF格式)")
print(f"  - iris_normalized.csv (CSV格式)")
print(f"  - iris_histograms.png (直方图)")
print(f"  - iris_scatterplots.png (散点图)")
print(f"  - normalization_stats.txt (统计信息)")
print(f"  - detailed_statistics.csv (详细统计摘要)")
print("=" * 50)