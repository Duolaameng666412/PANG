"""
算法基线对比实验 (Baseline Algorithm Comparison)
目标：证明 ISA-TS 相比于传统 SA 和 Greedy 算法在供应链金融网络优化中的绝对优势。
产出：算法收敛曲线对比图 (Convergence Curve)

对比基线：
- Greedy Search: 只接受更优解，极易陷入局部最优
- Standard SA: 标准模拟退火，无禁忌表、无拓扑修改
- ISA-TS (Proposed): 完整框架（禁忌表+拓扑修改+多种邻域操作）
"""

import os
import pickle
import copy
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import sys
from collections import deque

# ===================================================================
# 防御性编程：解决 Pickle 加载时的 __main__ 命名空间冲突
# ===================================================================
class SafeLabelEncoder:
    def __init__(self): pass
class FeatureNormalizer:
    def __init__(self): pass
setattr(sys.modules['__main__'], 'SafeLabelEncoder', SafeLabelEncoder)
setattr(sys.modules['__main__'], 'FeatureNormalizer', FeatureNormalizer)


def count_overloaded_edges(G):
    """统计超载边数"""
    violations = 0
    total_overcap = 0.0
    for u, v, data in G.edges(data=True):
        flow = data.get('actual_flow', 0)
        cap = data.get('capacity', 0)
        if flow > cap:
            violations += 1
            total_overcap += (flow - cap)
    return violations, total_overcap


class UniversalOptimizer:
    """
    通用优化器框架
    通过参数配置实现不同基线算法：
    - Greedy: 只接受更优解，无拓扑修改
    - Standard SA: 标准模拟退火，无拓扑修改
    - ISA-TS: 完整版（禁忌表+拓扑修改）
    """
    
    def __init__(self, G, topsis_scores, mode='ISA-TS'):
        self.G = copy.deepcopy(G)
        self.topsis_scores = topsis_scores
        self.mode = mode
        
        # 统一参数
        self.T_min = 0.1
        self.max_iter = 300  # 统一迭代次数
        
        # 固定惩罚系数和权重（与第二战役保持一致）
        self.penalty_current = 10.0
        self.w1 = 0.001   # 资金流方差权重
        self.w2 = 1.0     # 路径冗余度权重
        self.w3 = 0.1     # 信用成本权重
        
        # 根据模式配置算法特性
        if self.mode == 'ISA-TS':
            self.T_init = 2000.0
            self.alpha = 0.95
            self.use_tabu = True
            self.use_topology = True
            self.accept_worse = True
            self.tabu_list = deque(maxlen=50)
            
        elif self.mode == 'Standard-SA':
            self.T_init = 2000.0
            self.alpha = 0.95
            self.use_tabu = False
            self.use_topology = False
            self.accept_worse = True
            self.tabu_list = deque(maxlen=0)
            
        elif self.mode == 'Greedy':
            self.T_init = 2000.0
            self.alpha = 0.95
            self.use_tabu = False
            self.use_topology = False
            self.accept_worse = False  # 关键：不接受劣质解
            self.tabu_list = deque(maxlen=0)
        
        print(f"  [{mode}] 配置: 拓扑修改={self.use_topology}, 禁忌表={self.use_tabu}, 接受劣解={self.accept_worse}")
    
    def calculate_fitness(self, G):
        """计算综合适应度函数（与第二战役完全一致）"""
        # 目标1：资金流方差
        flows = [data.get('actual_flow', 0) for _, _, data in G.edges(data=True)]
        if flows:
            flows_arr = np.array(flows)
            mean_flow = np.mean(flows_arr)
            if mean_flow > 0:
                variance = np.var(flows_arr) / (mean_flow ** 2)
            else:
                variance = np.var(flows_arr)
        else:
            variance = 0.0
        
        # 目标2：路径冗余度
        if G.number_of_nodes() > 0:
            total_degree = 0
            total_weight = 0
            for node in G.nodes():
                importance = self.topsis_scores.get(node, 0.01)
                degree = G.degree(node)
                total_degree += degree * importance
                total_weight += importance
            redundancy = total_degree / total_weight if total_weight > 0 else 0.0
        else:
            redundancy = 0.0
        
        # 目标3：信用成本
        total_cost = 0.0
        total_flow = 0.0
        for _, _, data in G.edges(data=True):
            flow = data.get('actual_flow', 0)
            weight = data.get('weight', 1.0)
            total_cost += flow * weight
            total_flow += flow
        credit_cost = total_cost / total_flow if total_flow > 0 else 0.0
        
        # 容量惩罚
        total_overcap = 0.0
        for _, _, data in G.edges(data=True):
            flow = data.get('actual_flow', 0)
            cap = data.get('capacity', 0)
            if flow > cap:
                total_overcap += (flow - cap)
        penalty = total_overcap * self.penalty_current
        
        # 综合适应度（越小越好）
        fitness = (self.w1 * variance) - (self.w2 * redundancy) + (self.w3 * credit_cost) + penalty
        
        return fitness, penalty
    
    # ==========================================
    # 邻域操作
    # ==========================================
    def _reroute(self, G):
        """重路由：将资金从超载链路转移到其他链路"""
        overloaded = []
        for u, v, data in G.edges(data=True):
            flow = data.get('actual_flow', 0)
            cap = data.get('capacity', 0)
            if flow > cap and cap > 0:
                overloaded.append((u, v, flow - cap))
        
        if not overloaded:
            return G, None
        
        overloaded.sort(key=lambda x: x[2], reverse=True)
        u, v, overflow = overloaded[0]
        
        candidates = []
        for u2, v2, data2 in G.edges(data=True):
            if u2 == u and v2 != v:
                flow2 = data2.get('actual_flow', 0)
                cap2 = data2.get('capacity', 0)
                avail = cap2 - flow2
                if avail > 0:
                    candidates.append((v2, avail))
        
        if not candidates:
            return G, None
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        alt_v, avail = candidates[0]
        shift = min(overflow, avail)
        
        if shift <= 0:
            return G, None
        
        G[u][v]['actual_flow'] -= shift
        G[u][alt_v]['actual_flow'] += shift
        
        return G, ('reroute', u, v, alt_v, shift)
    
    def _writeoff(self, G):
        """砍单：直接减少超载链路的资金"""
        overloaded = []
        for u, v, data in G.edges(data=True):
            flow = data.get('actual_flow', 0)
            cap = data.get('capacity', 0)
            if flow > cap:
                overloaded.append((u, v, flow, cap))
        
        if not overloaded:
            return G, None
        
        u, v, flow, cap = random.choice(overloaded)
        overflow = flow - cap
        writeoff_ratio = random.uniform(0.1, 0.5)
        writeoff = overflow * writeoff_ratio
        
        G[u][v]['actual_flow'] = max(0, flow - writeoff)
        
        return G, ('writeoff', u, v, writeoff)
    
    def _rebalance(self, G):
        """再平衡：微调链路间资金分配"""
        edges = list(G.edges())
        if not edges:
            return G, None
        
        u, v = random.choice(edges)
        flow = G[u][v].get('actual_flow', 0)
        if flow <= 0:
            return G, None
        
        adjustment = flow * random.uniform(-0.1, 0.1)
        new_flow = max(0, flow + adjustment)
        
        cap = G[u][v].get('capacity', 0)
        if new_flow > flow and cap > 0 and new_flow > cap * 1.1:
            return G, None
        
        G[u][v]['actual_flow'] = new_flow
        
        return G, ('rebalance', u, v, flow, new_flow)
    
    def _new_edge(self, G):
        """新增边（仅ISA-TS使用）"""
        overloaded = []
        for u, v, data in G.edges(data=True):
            flow = data.get('actual_flow', 0)
            cap = data.get('capacity', 0)
            if flow > cap and cap > 0:
                overloaded.append((u, v, flow - cap))
        
        if not overloaded:
            return G, None
        
        overloaded.sort(key=lambda x: x[2], reverse=True)
        u, v, overflow = overloaded[0]
        
        candidates = []
        for node, score in self.topsis_scores.items():
            if node != u and node != v and not G.has_edge(u, node):
                candidates.append((node, score))
        
        if not candidates:
            return G, None
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        new_v = candidates[0][0]
        
        new_capacity = max(overflow * 0.5, 100.0)
        transfer = min(overflow, new_capacity)
        
        G.add_edge(u, new_v,
                   edge_type='new_channel',
                   actual_flow=transfer,
                   capacity=new_capacity,
                   weight=0.05,
                   risk_mean=0.1,
                   is_virtual=False)
        
        G[u][v]['actual_flow'] -= transfer
        
        return G, ('new_edge', u, new_v, transfer)
    
    def _del_node(self, G):
        """删除低重要性节点（仅ISA-TS使用）"""
        core_nodes = [n for n, attrs in G.nodes(data=True) 
                      if attrs.get('node_type') == 'CoreEnterprise']
        
        if len(core_nodes) < 5:
            return G, None
        
        worst = min(core_nodes, key=lambda x: self.topsis_scores.get(x, 0))
        G.remove_node(worst)
        
        return G, ('del_node', worst)
    
    def get_neighborhood_solution(self, current_G):
        """产生邻域解（根据模式限制操作空间）"""
        new_G = copy.deepcopy(current_G)
        
        if self.use_topology:
            # ISA-TS: 5种操作
            ops = ['reroute', 'writeoff', 'new_edge', 'del_node', 'rebalance']
            weights = [0.35, 0.15, 0.25, 0.15, 0.10]
        else:
            # Greedy / Standard SA: 3种操作
            ops = ['reroute', 'writeoff', 'rebalance']
            weights = [0.5, 0.3, 0.2]
        
        op = random.choices(ops, weights=weights, k=1)[0]
        
        if op == 'reroute':
            return self._reroute(new_G)
        elif op == 'writeoff':
            return self._writeoff(new_G)
        elif op == 'rebalance':
            return self._rebalance(new_G)
        elif op == 'new_edge':
            return self._new_edge(new_G)
        else:
            return self._del_node(new_G)
    
    def optimize(self):
        """执行优化主循环"""
        current_G = self.G
        current_fit, _ = self.calculate_fitness(current_G)
        
        best_G = copy.deepcopy(current_G)
        best_fit = current_fit
        
        T = self.T_init
        history = [current_fit]           # 当前解历史（可能震荡）
        best_history = [best_fit]         # 最优解历史（单调不增）✅ 用于画图
        
        for iteration in range(self.max_iter):
            for _ in range(40):
                new_G, move = self.get_neighborhood_solution(current_G)
                
                if move is None:
                    continue
                
                if self.use_tabu and move in self.tabu_list:
                    continue
                
                new_fit, _ = self.calculate_fitness(new_G)
                delta = new_fit - current_fit
                
                if delta < 0:
                    current_G = new_G
                    current_fit = new_fit
                    if self.use_tabu:
                        self.tabu_list.append(move)
                    if new_fit < best_fit:
                        best_G = copy.deepcopy(new_G)
                        best_fit = new_fit
                        
                elif self.accept_worse:
                    try:
                        accept_prob = np.exp(-delta / (T + 1e-10))
                        accept_prob = min(accept_prob, 0.5)
                    except OverflowError:
                        accept_prob = 0.0
                    
                    if random.random() < accept_prob:
                        current_G = new_G
                        current_fit = new_fit
                        if self.use_tabu:
                            self.tabu_list.append(move)
            
            T *= self.alpha
            history.append(current_fit)
            best_history.append(best_fit)  # 记录历史最优解
        
        # 最终统计
        final_violations, final_overcap = count_overloaded_edges(best_G)
        
        print(f"  [{self.mode}] 最终: Fitness={best_fit:.4f}, "
              f"超载边={final_violations}, 超载资金=${final_overcap:,.0f}")
        
        # ⚠️ 关键修正：返回 best_history（最优解历史）用于画图
        return best_history, final_violations, final_overcap


# ==========================================
# 绘图函数（绘制最优解收敛曲线）
# ==========================================
def plot_convergence_curves(best_histories, labels, colors, linestyles, title):
    """
    绘制最优解收敛曲线（单调不增）
    ⚠️ 关键：使用 best_history 而非 history
    """
    plt.figure(figsize=(10, 6), dpi=300)
    
    for hist, label, color, ls in zip(best_histories, labels, colors, linestyles):
        iters = range(len(hist))
        plt.plot(iters, hist, color=color, linestyle=ls, 
                 linewidth=2.5, label=label, alpha=0.9)
    
    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Iteration', fontsize=12, fontweight='bold')
    plt.ylabel('Best Fitness Value (Lower is Better)', fontsize=12, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11, loc='upper right', frameon=True)
    plt.tight_layout()
    
    return plt.gcf()


# ==========================================
# 主执行流程
# ==========================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 70)
    print("算法基线对比实验 (Baseline Algorithm Comparison)")
    print("=" * 70)
    
    # 1. 加载数据
    print("\n[加载] 读取网络数据...")
    pipeline_file = os.path.join(script_dir, "supply_chain_pipeline_output.pkl")
    with open(pipeline_file, 'rb') as f:
        pipeline_data = pickle.load(f)
    G_original = pipeline_data['fine_graphs'][0]
    
    topsis_file = os.path.join(script_dir, "entropy_topsis_results.pkl")
    with open(topsis_file, 'rb') as f:
        topsis_data = pickle.load(f)
    topsis_scores = topsis_data['scores']
    
    print(f"  网络规模: {G_original.number_of_nodes()} 节点, {G_original.number_of_edges()} 边")
    print(f"  节点重要性得分: {len(topsis_scores)} 个核心企业")
    
    # 2. 运行三个基线算法
    print("\n[训练] 开始训练...")
    print("-" * 70)
    
    # Greedy Search
    print("\n  训练 Greedy Search...")
    greedy = UniversalOptimizer(G_original, topsis_scores, mode='Greedy')
    best_hist_greedy, v_greedy, o_greedy = greedy.optimize()
    
    # Standard SA
    print("\n  训练 Standard SA...")
    sa = UniversalOptimizer(G_original, topsis_scores, mode='Standard-SA')
    best_hist_sa, v_sa, o_sa = sa.optimize()
    
    # ISA-TS
    print("\n  训练 ISA-TS...")
    isa = UniversalOptimizer(G_original, topsis_scores, mode='ISA-TS')
    best_hist_isa, v_isa, o_isa = isa.optimize()
    
    # 3. 汇总结果
    print("\n" + "=" * 70)
    print("算法对比结果汇总")
    print("=" * 70)
    print(f"{'算法':<20} {'最终Fitness':<15} {'超载边数':<12} {'超载资金':<15}")
    print("-" * 70)
    print(f"{'Greedy Search':<20} {best_hist_greedy[-1]:<15.2f} {v_greedy:<12} ${o_greedy:>12,.0f}")
    print(f"{'Standard SA':<20} {best_hist_sa[-1]:<15.2f} {v_sa:<12} ${o_sa:>12,.0f}")
    print(f"{'ISA-TS (Proposed)':<20} {best_hist_isa[-1]:<15.2f} {v_isa:<12} ${o_isa:>12,.0f}")
    print("-" * 70)
    
    # 计算改善率
    improvement_vs_greedy = (best_hist_greedy[-1] - best_hist_isa[-1]) / best_hist_greedy[-1] * 100
    improvement_vs_sa = (best_hist_sa[-1] - best_hist_isa[-1]) / best_hist_sa[-1] * 100
    
    print(f"\n ISA-TS 相比 Greedy 改善: {improvement_vs_greedy:.1f}%")
    print(f"ISA-TS 相比 Standard SA 改善: {improvement_vs_sa:.1f}%")
    
    # 4. 绘制收敛曲线（使用最优解历史）
    print("\n[绘图] 生成收敛曲线...")
    
    best_histories = [best_hist_greedy, best_hist_sa, best_hist_isa]
    labels = ['Greedy Search (Local Trap)', 'Standard SA', 'ISA-TS (Proposed)']
    colors = ['#2ca02c', '#ff7f0e', '#d62728']
    linestyles = [':', '--', '-']
    
    fig = plot_convergence_curves(
        best_histories, labels, colors, linestyles,
        'Algorithm Convergence Comparison on Supply Chain Network'
    )
    
    # 保存图片
    output_png = os.path.join(script_dir, 'algorithm_convergence_comparison.png')
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"  图片已保存: {output_png}")
    
    # 可选：显示图片
    plt.show()
    
    # 5. 保存结果
    output_file = os.path.join(script_dir, "baseline_comparison_results.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump({
            'greedy': {'best_history': best_hist_greedy, 'final_violations': v_greedy, 'final_overcap': o_greedy},
            'standard_sa': {'best_history': best_hist_sa, 'final_violations': v_sa, 'final_overcap': o_sa},
            'isa_ts': {'best_history': best_hist_isa, 'final_violations': v_isa, 'final_overcap': o_isa},
            'improvement_vs_greedy': improvement_vs_greedy,
            'improvement_vs_sa': improvement_vs_sa
        }, f)
    
    print(f"\n完整结果已保存至: {output_file}")
    
    print("\n" + "=" * 70)
    print("算法基线对比实验完成！")
    print("=" * 70)