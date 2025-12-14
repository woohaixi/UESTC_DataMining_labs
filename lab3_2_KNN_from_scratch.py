import csv
import os
import sys
from math import sqrt
from collections import defaultdict
from typing import List

# ==================== 1. 数据结构====================
class Data:
    def __init__(self, features: List[float], label: str):
        self.data = features  # 特征向量
        self.label = label  # 真实标签


# ==================== 2. 主类：KnnClassifier====================
class KnnClassifier:
    def __init__(self, train_path: str, k: int = 5, standardize: bool = True):
        self.k = k
        self.standardize = standardize
        self.train_set = self._load_data(train_path)
        self.means = None
        self.stds = None
        if standardize:
            self._compute_scaling_params()

    def _load_data(self, file_path: str) -> List[Data]:
        """对应 Java 的 loadDataSet"""
        if not os.path.exists(file_path):
            print(f"错误：文件不存在 {file_path}")
            sys.exit(1)

        dataset = []
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].strip() == '':
                    continue
                features = [float(x) for x in row[:-1]]
                label = row[-1].strip()
                dataset.append(Data(features, label))

        print(f"加载 {file_path}: {len(dataset)} 条数据")
        return dataset

    def _compute_scaling_params(self):
        """手动 Z-score 标准化参数（训练集上计算）"""
        if not self.train_set:
            return
        n_features = len(self.train_set[0].data)
        sums = [0.0] * n_features
        sums_sq = [0.0] * n_features
        n = len(self.train_set)

        for data in self.train_set:
            for i, val in enumerate(data.data):
                sums[i] += val
                sums_sq[i] += val * val

        self.means = [s / n for s in sums]
        variances = [ssq / n - mean ** 2 for ssq, mean in zip(sums_sq, self.means)]
        self.stds = [sqrt(var) if var > 0 else 1.0 for var in variances]

    def _standardize(self, features: List[float]) -> List[float]:
        if not self.standardize or self.means is None:
            return features
        return [(x - mean) / std for x, mean, std in zip(features, self.means, self.stds)]

    def get_dist(self, test_features: List[float], train_data: Data) -> float:
        test_std = self._standardize(test_features)
        train_std = self._standardize(train_data.data)
        sum_sq = 0.0
        for i in range(len(test_std)):
            sum_sq += (test_std[i] - train_std[i]) ** 2
        return sqrt(sum_sq)

    def classify(self, test_features: List[float]) -> str:
        distances = []
        # 第1步：计算所有距离
        for i, train_data in enumerate(self.train_set):
            dist = self.get_dist(test_features, train_data)
            distances.append((dist, i))

        vote_map = defaultdict(int)

        # 第2步：手选 k 个最近邻
        temp_distances = distances.copy()
        for _ in range(self.k):
            if not temp_distances:
                break
            min_dist = float('inf')
            min_idx = -1
            for j in range(len(temp_distances)):
                if temp_distances[j][0] < min_dist:
                    min_dist = temp_distances[j][0]
                    min_idx = j

            if min_idx == -1:
                print("error")
                sys.exit(0)

            nearest_label = self.train_set[temp_distances[min_idx][1]].label
            vote_map[nearest_label] += 1
            temp_distances.pop(min_idx)

        # 第3步：投票
        if not vote_map:
            return "unknown"
        return max(vote_map.items(), key=lambda x: x[1])[0]

    def predict_file(self, test_path: str, output_dir: str = "output"):
        """predict() + 完整评估与保存"""
        test_set = self._load_data(test_path)
        os.makedirs(output_dir, exist_ok=True)

        correct = 0
        predictions = []
        print(f"\n开始预测测试集（k={self.k}，标准化={'是' if self.standardize else '否'}）...")

        for i, test_data in enumerate(test_set):
            if i % 10 == 0 and len(test_set) > 20:
                print(f"  预测进度: {i}/{len(test_set)}")

            pred = self.classify(test_data.data)
            predictions.append(pred)
            print(f"预测label: {pred} 真实label: {test_data.label}", end="")
            if pred == test_data.label:
                correct += 1
                print(" [正确]")
            else:
                print(" [错误]")

        accuracy = correct * 100.0 / len(test_set)
        print(f"\n准确率: {accuracy:.2f}%")

        # 保存详细结果
        self._save_detailed_report(test_set, predictions, accuracy, output_dir)

    def _save_detailed_report(self, test_set, predictions, accuracy, output_dir):
        wrong_cases = []
        with open(os.path.join(output_dir, "knn_predictions.csv"), "w", encoding="utf-8") as f:
            f.write("sepal_length,sepal_width,petal_length,petal_width,true_label,predicted,correct\n")
            for data, pred in zip(test_set, predictions):
                correct = "correct" if pred == data.label else "wrong"
                if correct == "wrong":
                    wrong_cases.append((data, pred))
                f.write(",".join(map(str, data.data + [data.label, pred, correct])) + "\n")

        with open(os.path.join(output_dir, "performance_report.txt"), "w", encoding="utf-8") as f:
            f.write("=== 手写KNN分类器实验报告 ===\n\n")
            f.write(f"训练样本数: {len(self.train_set)}\n")
            f.write(f"测试样本数: {len(test_set)}\n")
            f.write(f"K 值: {self.k}\n")
            f.write(f"是否标准化: {'是' if self.standardize else '否'}\n")
            f.write(f"准确率: {accuracy:.2f}%\n")
            f.write(f"错误预测数量: {len(wrong_cases)}\n\n")
            if wrong_cases:
                f.write("错误预测样本详情:\n")
                for i, (data, pred) in enumerate(wrong_cases, 1):
                    f.write(f"{i}. 真实: {data.label}, 预测: {pred}, 特征: {data.data}\n")

        print(f"\n结果已保存到 {output_dir}/ 目录")


if __name__ == "__main__":
    knn = KnnClassifier(
        train_path="input/iris-train.csv",
        k=5,  # 可改成 1, 3, 5, 7 测试
        standardize=True  # 建议开启，对 iris 效果更好
    )
    knn.predict_file("input/iris-test.csv", output_dir="output/lab3_2")