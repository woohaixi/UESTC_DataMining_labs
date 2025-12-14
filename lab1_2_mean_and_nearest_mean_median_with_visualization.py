import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.impute import KNNImputer
import os
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns


class LaborMissingValueHandler:
    def __init__(self, data_path):
        """
        初始化Labor数据缺失值处理器

        Parameters:
        data_path: ARFF文件路径
        """
        self.data_path = data_path
        self.data = None
        self.meta = None
        self.numeric_cols = []
        self.categorical_cols = []
        self.original_data = None

    def load_data(self):
        """加载ARFF数据"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"找不到文件: {self.data_path}")

        data, meta = arff.loadarff(self.data_path)
        self.data = pd.DataFrame(data)
        self.meta = meta
        self.original_data = self.data.copy()

        # 解码字节字符串
        self._decode_bytes()
        # 检测列类型
        self._detect_column_types()
        # 转换缺失值标记
        self._convert_missing_values()

        print(f"数据加载完成: {self.data.shape}")
        print(f"数值列: {self.numeric_cols}")
        print(f"分类列: {self.categorical_cols}")
        return self.data

    def _decode_bytes(self):
        """解码字节字符串为普通字符串"""
        for col in self.data.columns:
            if self.data[col].dtype == object:
                if self.data[col].apply(lambda x: isinstance(x, bytes)).any():
                    self.data[col] = self.data[col].apply(
                        lambda x: x.decode('utf-8') if isinstance(x, bytes) else x
                    )

    def _convert_missing_values(self):
        """将?转换为NaN以便处理"""
        for col in self.data.columns:
            if self.data[col].dtype == object:
                # 将字符串'?'转换为NaN
                self.data[col] = self.data[col].replace('?', np.nan)
            else:
                # 数值列中可能存在的?标记（虽然ARFF中数值列通常用NaN）
                self.data[col] = self.data[col].replace('?', np.nan)

    def _detect_column_types(self):
        """检测数值列和分类列"""
        self.numeric_cols = []
        self.categorical_cols = []

        for col in self.data.columns:
            if col == 'class':
                continue

            if self.data[col].dtype in [np.int64, np.float64]:
                self.numeric_cols.append(col)
            else:
                self.categorical_cols.append(col)

    def get_missing_stats(self):
        """获取缺失值统计"""
        if self.data is None:
            raise ValueError("请先加载数据")

        missing_info = {}
        total_missing = 0

        print("\n=== 缺失值统计 ===")
        for col in self.data.columns:
            missing_count = self.data[col].isna().sum()
            missing_percentage = (missing_count / len(self.data)) * 100
            missing_info[col] = {
                'missing_count': missing_count,
                'missing_percentage': missing_percentage
            }
            total_missing += missing_count

            if missing_count > 0:
                print(f"  {col}: {missing_count}个缺失 ({missing_percentage:.1f}%)")

        missing_info['total_missing'] = total_missing
        print(f"总缺失值: {total_missing}")
        return missing_info

    def strategy1_complete_data_mean(self):
        """
        策略一：所有完整数据的均值/众数填充

        数值列：使用该列所有非缺失值的均值
        分类列：使用该列最频繁的类别（众数）
        """
        if self.data is None:
            raise ValueError("请先加载数据")

        df_filled = self.data.copy()
        fill_values = {}

        print("\n=== 策略一：完整数据均值/众数填充 ===")

        # 处理数值列 - 使用均值
        for col in self.numeric_cols:
            missing_mask = df_filled[col].isna()
            if missing_mask.any():
                non_missing = df_filled[col][~missing_mask]
                if len(non_missing) > 0:
                    mean_val = non_missing.mean()
                    df_filled[col] = df_filled[col].fillna(mean_val)
                    fill_values[col] = f"均值: {mean_val:.4f}"
                    print(f"  数值列 '{col}': {fill_values[col]}")

        # 处理分类列 - 使用众数
        for col in self.categorical_cols:
            missing_mask = df_filled[col].isna()
            if missing_mask.any():
                non_missing = df_filled[col][~missing_mask]
                if len(non_missing) > 0:
                    mode_val = non_missing.mode().iloc[0]
                    df_filled[col] = df_filled[col].fillna(mode_val)
                    fill_values[col] = f"众数: '{mode_val}'"
                    print(f"  分类列 '{col}': {fill_values[col]}")

        return df_filled, fill_values

    def strategy2_nearest_neighbor(self, k=5, use_median=False):
        """
        策略二：最临近数据的均值/中位数填充

        Parameters:
        k: 最近邻数量
        use_median: 是否使用中位数（False则使用均值）
        """
        if self.data is None:
            raise ValueError("请先加载数据")

        df_filled = self.data.copy()
        strategy_name = "中位数" if use_median else "均值"
        weights = 'uniform' if use_median else 'distance'

        print(f"\n=== 策略二：最临近数据{strategy_name}填充 (k={k}) ===")

        # 只对数值列使用KNN填充
        if self.numeric_cols:
            print(f"  对数值列进行KNN填充: {self.numeric_cols}")

            # 使用KNNImputer
            imputer = KNNImputer(n_neighbors=k, weights=weights)
            df_filled[self.numeric_cols] = imputer.fit_transform(df_filled[self.numeric_cols])
            print(f"  数值列KNN填充完成")

        # 分类列使用众数填充
        for col in self.categorical_cols:
            missing_mask = df_filled[col].isna()
            if missing_mask.any():
                non_missing = df_filled[col][~missing_mask]
                if len(non_missing) > 0:
                    mode_val = non_missing.mode().iloc[0]
                    df_filled[col] = df_filled[col].fillna(mode_val)
                    print(f"  分类列 '{col}': 众数 '{mode_val}'")

        return df_filled

    def save_arff(self, df, output_path):
        """保存为ARFF格式"""
        header = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                if line.strip().startswith('@DATA'):
                    break
                header.append(line)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.writelines(header)
            f.write('@DATA\n')
            for idx, row in df.iterrows():
                row_str = []
                for col in df.columns:
                    val = row[col]
                    if pd.isna(val):
                        row_str.append('?')
                    elif isinstance(val, (np.float64, float)):
                        row_str.append(f"{val:.6g}")
                    else:
                        row_str.append(str(val))
                f.write(','.join(row_str) + '\n')
        print(f"保存成功: {output_path}")

    def compare_strategies(self, df1, df2, strategy1_name, strategy2_name):
        """比较两种策略的填充结果"""
        print(f"\n=== 策略比较: {strategy1_name} vs {strategy2_name} ===")

        for col in self.numeric_cols:
            if self.data[col].isna().any():
                val1 = df1[col].mean()
                val2 = df2[col].mean()
                diff = abs(val1 - val2)
                print(f"  {col}: {strategy1_name}={val1:.4f}, {strategy2_name}={val2:.4f}, 差异={diff:.4f}")

    def visualize_data(self, df_original, df_filled, output_dir):
        """数据可视化 (直方图 + 散点图/柱状图)"""
        print("\n=== Step 5: 数据可视化 ===")
        df_original['class_str'] = df_original['class'].apply(
            lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x))
        df_filled['class_str'] = df_filled['class'].apply(
            lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x))

        # 1. 直方图 (hist): 数值特征分布 (原 vs 填充后)
        num_cols_to_plot = min(4, len(self.numeric_cols))  # 限4个避免图太挤
        fig, axs = plt.subplots(2, num_cols_to_plot, figsize=(15, 8))
        if num_cols_to_plot == 1:
            axs = axs.reshape(-1, 1)
        for i, col in enumerate(self.numeric_cols[:num_cols_to_plot]):
            # 原数据
            axs[0, i].hist(df_original[col].dropna(), bins=10, alpha=0.7, label='Original', color='blue')
            axs[0, i].set_title(f'Original: {col}')
            axs[0, i].set_xlabel(col)
            axs[0, i].set_ylabel('Frequency')

            # 填充后
            axs[1, i].hist(df_filled[col], bins=10, alpha=0.7, label='Filled', color='green')
            axs[1, i].set_title(f'Filled: {col}')
            axs[1, i].set_xlabel(col)
            axs[1, i].set_ylabel('Frequency')
        plt.tight_layout()
        histogram_path = os.path.join(output_dir, 'labor_histograms.png')
        plt.savefig(histogram_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"直方图保存: {histogram_path}")

        # 2. 散点图 (scatter): 选2对数值特征
        scatter_pairs = []
        # 检查存在的数值列对
        possible_pairs = [
            ('duration', 'working-hours'),
            ('wage-increase-first-year', 'wage-increase-second-year'),
            ('standby-pay', 'shift-differential'),
            ('statutory-holidays', 'working-hours')
        ]
        for x_col, y_col in possible_pairs:
            if x_col in self.numeric_cols and y_col in self.numeric_cols:
                scatter_pairs.append((x_col, y_col))
                if len(scatter_pairs) >= 2:  # 最多2对
                    break

        if scatter_pairs:
            fig, axs = plt.subplots(1, len(scatter_pairs), figsize=(12, 5))
            if len(scatter_pairs) == 1:
                axs = [axs]
            for i, (x_col, y_col) in enumerate(scatter_pairs):
                sns.scatterplot(data=df_filled, x=x_col, y=y_col, hue='class_str', palette='Set1', ax=axs[i])
                axs[i].set_title(f'Scatter: {x_col} vs {y_col}')
            plt.tight_layout()
            scatter_path = os.path.join(output_dir, 'labor_scatterplots.png')
            plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
            plt.show()
            print(f"散点图保存: {scatter_path}")
        else:
            print("没有找到合适的数值列对进行散点图绘制")

        # 3. 分类特征柱状图 (bar): 分类列分布按class
        if self.categorical_cols:
            num_cat_to_plot = min(3, len(self.categorical_cols))  # 限3个
            fig, axs = plt.subplots(1, num_cat_to_plot, figsize=(15, 5))
            if num_cat_to_plot == 1:
                axs = [axs]
            for i, col in enumerate(self.categorical_cols[:num_cat_to_plot]):
                crosstab = pd.crosstab(df_filled[col], df_filled['class_str'])
                crosstab.plot(kind='bar', ax=axs[i])
                axs[i].set_title(f'Bar: {col} by Class')
                axs[i].set_xlabel(col)
                axs[i].set_ylabel('Count')
                axs[i].legend(title='Class')
            plt.tight_layout()
            bar_path = os.path.join(output_dir, 'labor_barplots.png')
            plt.savefig(bar_path, dpi=300, bbox_inches='tight')
            plt.show()
            print(f"柱状图保存: {bar_path}")


def main():
    """主函数"""
    # 创建处理器
    handler = LaborMissingValueHandler('input/labor.arff')

    # 加载数据
    data = handler.load_data()

    # 获取缺失值统计
    missing_stats = handler.get_missing_stats()

    # 创建输出目录 - 修改为 lab1_2
    output_dir = 'output/lab1_2'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 策略一：完整数据均值/众数填充
    df_strategy1, fill_values1 = handler.strategy1_complete_data_mean()
    output1 = os.path.join(output_dir, 'labor_strategy1_mean.arff')
    handler.save_arff(df_strategy1, output1)

    # 策略二：最临近数据均值填充
    df_strategy2_mean = handler.strategy2_nearest_neighbor(k=5, use_median=False)
    output2 = os.path.join(output_dir, 'labor_strategy2_knn_mean.arff')
    handler.save_arff(df_strategy2_mean, output2)

    # 策略二变体：最临近数据中位数填充
    df_strategy2_median = handler.strategy2_nearest_neighbor(k=5, use_median=True)
    output3 = os.path.join(output_dir, 'labor_strategy2_knn_median.arff')
    handler.save_arff(df_strategy2_median, output3)

    # 比较策略
    handler.compare_strategies(df_strategy1, df_strategy2_mean, "全局均值", "KNN均值")
    handler.compare_strategies(df_strategy2_mean, df_strategy2_median, "KNN均值", "KNN中位数")

    # 可视化 (原数据 vs 策略一填充后)
    handler.visualize_data(handler.original_data, df_strategy1, output_dir)

    # 保存统计信息
    stats_path = os.path.join(output_dir, 'missing_value_handling_stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("=== 缺失值处理统计信息 ===\n")
        f.write(f"数据集: labor.arff\n")
        f.write(f"总缺失值: {missing_stats['total_missing']}\n")
        f.write(f"数值列数量: {len(handler.numeric_cols)}\n")
        f.write(f"分类列数量: {len(handler.categorical_cols)}\n\n")

        f.write("各列缺失统计:\n")
        for col, stats in missing_stats.items():
            if col != 'total_missing' and stats['missing_count'] > 0:
                f.write(f"- {col}: {stats['missing_count']}个缺失 ({stats['missing_percentage']:.1f}%)\n")

        f.write(f"\n策略一填充值:\n")
        for col, value in fill_values1.items():
            f.write(f"- {col}: {value}\n")

    print(f"统计信息保存: {stats_path}")

    print("\n" + "=" * 50)
    print("=== 所有处理完成 ===")
    print(f"输出目录: {output_dir}")
    print(f"策略一 (全局均值/众数): {output1}")
    print(f"策略二 (KNN均值): {output2}")
    print(f"策略二变体 (KNN中位数): {output3}")
    print(f"可视化图表: labor_histograms.png, labor_scatterplots.png, labor_barplots.png")
    print(f"统计信息: missing_value_handling_stats.txt")
    print("=" * 50)


if __name__ == "__main__":
    main()