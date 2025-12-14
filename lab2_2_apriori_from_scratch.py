# -*- coding: utf-8 -*-
import os
import re
import itertools
from collections import defaultdict
from typing import Set, Dict, List, Tuple

class AprioriAlgorithm:
    def __init__(self, txDatabase: Dict[int, Set[str]], minSup: float, minConf: float):
        self.txDatabase = txDatabase                  # 事务数据库 Map<Integer, Set<String>>
        self.minSup = minSup
        self.minConf = minConf
        self.txDatabaseCount = len(txDatabase)        # 事务总数
        self.freqItemSet = {}                          # Map<Integer, Set<Set<String>>>  k -> 频繁k项集
        self.associationRules = defaultdict(set)       # Map<Set<String>, Set<Set<String>>>  前件 -> 后件集合

    def findAllFreqItemSet(self):
        print("=== 开始挖掘频繁项集 ===")
        # (1) 频繁1-项集
        freqOneItemSet = self.find_Frequent_One_Itemsets()
        print(f"频繁1-项集: {len(freqOneItemSet)} 个")
        self.freqItemSet[1] = freqOneItemSet

        k = 2
        while True:
            candFreqKItemsets = self.apriori_Gen(k, self.freqItemSet[k-1])
            freqKItemSetMap = self.getFreqKItemSet(k, candFreqKItemsets)
            if not freqKItemSetMap:
                break
            self.freqItemSet[k] = freqKItemSetMap
            print(f"频繁{k}-项集: {len(freqKItemSetMap)} 个")
            k += 1

    def find_Frequent_One_Itemsets(self) -> Dict[Set[str], float]:
        item1SetMap = defaultdict(int)
        for trans in self.txDatabase.values():
            for item in trans:
                item1SetMap[frozenset([item])] += 1

        L1 = {}
        for itemset, count in item1SetMap.items():
            support = count / self.txDatabaseCount
            if support >= self.minSup:
                L1[itemset] = support
        return L1

    def apriori_Gen(self, k: int, freqKItemSet: Dict[Set[str], float]) -> Set[Set[str]]:
        candFreqKItemSet = set()
        items = list(freqKItemSet.keys())

        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                set1 = sorted(items[i])
                set2 = sorted(items[j])
                if set1[:k-2] == set2[:k-2]:  # 前k-2项相同
                    candi = items[i] | items[j]
                    # 剪枝：检查所有(k-1)子集是否都在频繁集中
                    if self.has_infrequent_subset(candi, freqKItemSet):
                        continue
                    candFreqKItemSet.add(candi)
        return candFreqKItemSet

    def has_infrequent_subset(self, candiItems: Set[str], freqKItemSet: Dict[Set[str], float]) -> bool:
        # 判断候选集 candiItems 是否有不频繁的 (k-1) 子集
        for subset in itertools.combinations(candiItems, len(candiItems) - 1):
            if frozenset(subset) not in freqKItemSet:
                return True
        return False

    def getFreqKItemSet(self, k: int, candFreqKItemsets: Set[Set[str]]) -> Dict[Set[str], float]:
        candFreqKItemSetMap = defaultdict(int)
        for tid, trans in self.txDatabase.items():
            for s in candFreqKItemsets:
                if s.issubset(trans):
                    candFreqKItemSetMap[frozenset(s)] += 1

        freqKItemSetMap = {}
        for itemset, count in candFreqKItemSetMap.items():
            support = count / self.txDatabaseCount
            if support >= self.minSup:
                freqKItemSetMap[itemset] = support
        return freqKItemSetMap

    def findAssociationRules(self):
        print(f"\n=== 生成关联规则 (minConf={self.minConf}) ===")
        self.associationRules.clear()

        for k in self.freqItemSet:
            if k < 2: continue
            for itemSet, sup in self.freqItemSet[k].items():
                n = len(itemSet)
                for i in range(1, n):  # 前件长度从1到n-1
                    for conditionSet in itertools.combinations(itemSet, i):
                        conditionSet = frozenset(conditionSet)
                        conclusionSet = itemSet - conditionSet

                        sup1 = self.freqItemSet[len(conditionSet)][conditionSet]
                        conf1 = sup / sup1
                        if conf1 >= self.minConf:
                            self.associationRules[conditionSet].add(conclusionSet)

                        # 反向也检查
                        sup2 = self.freqItemSet[len(conclusionSet)][conclusionSet]
                        conf2 = sup / sup2
                        if conf2 >= self.minConf:
                            self.associationRules[conclusionSet].add(conditionSet)

        # 去重 + 排序输出
        rules = []
        for ant, cons_list in self.associationRules.items():
            for con in cons_list:
                sup = self.freqItemSet[len(ant | con)][ant | con]
                conf = sup / self.freqItemSet[len(ant)][ant]
                lift = conf / self.freqItemSet[len(con)][con]
                rules.append((ant, con, sup, conf, lift))

        rules.sort(key=lambda x: (-x[3], -x[2]))  # 按置信度、支持度降序
        print(f"共发现 {len(rules)} 条强关联规则\n")
        for i, (ant, con, sup, conf, lift) in enumerate(rules[:20]):
            ant_str = ", ".join(sorted(ant))
            con_str = ", ".join(sorted(con))
            print(f"{i+1:2}. {{ {ant_str} }} ==> {{ {con_str} }}")
            print(f"     supp={sup:.3f}, conf={conf:.3f}, lift={lift:.2f}")

# ====================== 主程序 ======================
def load_weather_arff(path="input/weather.nominal.arff") -> Dict[int, Set[str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, encoding='utf-8') as f:
        lines = f.readlines()

    data_start = False
    attributes = []
    DB = {}
    tid = 0

    for line in lines:
        line = line.strip()
        if not line or line.startswith('%'): continue
        if line.lower().startswith('@attribute'):
            parts = re.split(r'\s+', line, 2)
            attr_name = parts[1].strip("'\"")
            values_str = parts[2].strip()
            if values_str.startswith('{'):
                values = [v.strip().strip("'\"") for v in values_str[1:-1].split(',')]
                attributes.append((attr_name, values))
        elif line.lower().startswith('@data'):
            data_start = True
        elif data_start and line:
            values = [v.strip() for v in line.split(',')]
            trans = set()
            for (attr, _), val in zip(attributes, values):
                if val and val != '?':
                    trans.add(f"{attr}={val}")
            if trans:
                DB[tid] = frozenset(trans)
                tid += 1
    print(f"成功加载 {len(DB)} 条事务")
    return DB

if __name__ == "__main__":
    DB = load_weather_arff()
    apr = AprioriAlgorithm(DB, minSup=0.15, minConf=0.9)
    apr.findAllFreqItemSet()
    apr.findAssociationRules()