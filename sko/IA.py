#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Time    : 2019/9/16
# @Author  : github.com/guofei9987


import numpy as np
from sko.GA import GA_TSP
from scipy import spatial


# Limit each float64 distance block to about 8 MiB (at least one row).
_DISTANCE_BLOCK_ELEMENTS = 1 << 20


# %%
def immune_ranking(self, T=0.7, alpha=0.95):
    '''

    :param self: GA_TSP class, IA_TSP can be established upon Genetic Algorithm
    :param T: float, 抗体与抗体之间的亲和度阈值，大于这个阈值认为亲和，否则认为不亲和
    :param alpha: float, 多样性评价指数，也就是抗体和抗原的重要性/抗体浓度重要性
    :return: numpy.array 期望繁殖概率
    '''
    T, alpha = self.T, self.alpha

    # part1：抗体与抗原的亲和度
    A = 1 / self.Y

    # part2：抗体浓度（抗体与抗体之间的亲和度）
    # The combined parent and offspring pool can be larger than size_pop.
    n = len(self.Chrom)
    block_size = max(1, _DISTANCE_BLOCK_ELEMENTS // n)
    counts = np.empty(n, dtype=np.intp)
    for start in range(0, n, block_size):
        rows = slice(start, start + block_size)
        distances = spatial.distance.cdist(self.Chrom[rows], self.Chrom, metric='hamming')
        counts[rows] = np.count_nonzero(distances < 1 - T, axis=1)
        del distances  # Release this block before allocating the next one.
    S = (counts - 1) / (self.size_pop - 1)  # 抗体浓度。减一是因为自己与自己一定相似，应当排除
    self.FitV = alpha * A / A.sum() + (1 - alpha) * S / (S.sum() + 1e-5)
    return self.FitV


class IA_TSP(GA_TSP):
    def __init__(self, func, n_dim, size_pop=50, max_iter=200, prob_mut=0.001, T=0.7, alpha=0.95):
        super().__init__(func, n_dim, size_pop, max_iter, prob_mut)
        self.T, self.alpha = T, alpha

    ranking = immune_ranking
