# -*- coding: utf-8 -*-
"""
婴儿14点统一骨架的图结构定义
物理连接+多层语义连接
"""

import numpy as np
from .tools import edge2mat, get_hierarchical_graph

class InfantSkeleton:
    def __init__(self):
        self.num_node = 17  # 17点婴儿骨架
        self.CoM = 13       # 髋中点
        # 分组方案（仿照NTU，顺序与骨架结构一致）
        # 0: 颈部, 1: 右肩, 2: 右肘, 3: 右腕, 4: 左肩, 5: 左肘, 6: 左腕, 7: 右髋, 8: 右膝, 9: 右踝, 10: 左髋, 11: 左膝, 12: 左踝, 13: 髋中点, 14: 鼻子, 15: 左眼, 16: 右眼
        self.groups = [
            [14, 15, 16],      # 头部（鼻子、左眼、右眼）
            [0],               # 颈部
            [4, 5, 6],         # 左上肢
            [1, 2, 3],         # 右上肢
            [10, 11, 12],      # 左下肢
            [7, 8, 9],         # 右下肢
            [13]               # 髋部中心
        ]
        self.A = self.get_adjacency_matrix()
        # 兼容主入口edge属性
        self.edge = self.get_all_edges()

    def get_adjacency_matrix(self):
        edges = self.get_edgeset()
        A = get_hierarchical_graph(self.num_node, edges)  # (L, 3, 17, 17)
        return A

    def get_edgeset(self):
        groups = [list(g) for g in self.groups]
        # 生成多层次边集，仿照NTU的get_edgeset
        identity = []
        forward_hierarchy = []
        reverse_hierarchy = []
        for i in range(len(groups) - 1):
            self_link = groups[i] + groups[i + 1]
            self_link = [(j, j) for j in self_link]
            identity.append(self_link)
            forward_g = []
            for j in groups[i]:
                for k in groups[i + 1]:
                    forward_g.append((j, k))
            forward_hierarchy.append(forward_g)
            reverse_g = []
            for j in groups[-1 - i]:
                for k in groups[-2 - i]:
                    reverse_g.append((j, k))
            reverse_hierarchy.append(reverse_g)
        edges = []
        for i in range(len(groups) - 1):
            edges.append([identity[i], forward_hierarchy[i], reverse_hierarchy[-1 - i]])
        return edges

    def get_all_edges(self):
        # 汇总所有分组间的物理连接边（不含自连接）
        edges = []
        for i in range(len(self.groups) - 1):
            for j in self.groups[i]:
                for k in self.groups[i + 1]:
                    edges.append((j, k))
                    edges.append((k, j))
        # 加上自连接
        for i in range(self.num_node):
            edges.append((i, i))
        return edges

    @staticmethod
    def get_edges():
        """已废弃：保留兼容性空实现"""
        return [] 