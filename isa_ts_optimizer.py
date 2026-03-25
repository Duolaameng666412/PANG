"""
ISA-TS 资金流优化分配器
基于论文算法1设计

核心修正：
1. 目标函数在整个优化过程中保持稳定（固定惩罚系数）
2. 支持拓扑修改操作（新增边、删除节点）
3. 流量重分配与拓扑优化双轨并行
"""

import os
import pickle
import copy
import random
import numpy as np
import networkx as nx
import sys
from collections import deque

# ===================================================================
# 防御性编程
# ===================================================================
class SafeLabelEncoder:
    def __init__(self):
        self.classes_ = np.array([])
        self.class_to_idx = {}
    def fit(self, labels): pass
    def transform(self, labels): return np.array([0])
    def fit_transform(self, labels): return np.array([0])

class FeatureNormalizer:
    def __init__(self): pass
    def fit_transform(self, graphs): return graphs

setattr(sys.modules['__main__'], 'SafeLabelEncoder', SafeLabelEncoder)
setattr(sys.modules['__main__'], 'FeatureNormalizer', FeatureNormalizer)
# ===================================================================


def count_overloaded_edges(G):
    """
    统计超载边数（全局函数）
    返回: (超载边数, 超载资金总额, 坏账边数, 坏账金额)
    """
    violations = 0
    total_overcap = 0.0
    bad_debt_count = 0
    bad_debt_amount = 0.0
    
    for u, v, data in G.edges(data=True):
        flow = data.get('actual_flow', 0)
        cap = data.get('capacity', 0)
        if flow > cap:
            violations += 1
            total_overcap += (flow - cap)
            if cap == 0:
                bad_debt_count += 1
                bad_debt_amount += (flow - cap)
    
    return violations, total_overcap, bad_debt_count, bad_debt_amount


class ISATSOptimizer:
    def __init__(self, G, topsis_scores, 
                 T_init=2000.0, T_min=0.1, alpha=0.95, 
                 tabu_size=50, max_iter=500):
        """
        初始化改进模拟退火-禁忌搜索优化器
        
        基于原论文 Algorithm 1 设计，支持拓扑修改操作
        关键修正：惩罚系数固定，目标函数在整个优化过程中保持稳定
        """
        self.G = copy.deepcopy(G)
        self.topsis_scores = topsis_scores
        
        # 模拟退火参数
        self.T_init = T_init
        self.T_min = T_min
        self.alpha = alpha
        self.max_iter = max_iter
        
        # 禁忌搜索参数
        self.tabu_list = deque(maxlen=tabu_size)
        
        # 关键修正：惩罚系数固定，不随温度变化
        self.penalty_initial = 10.0
        self.penalty_current = self.penalty_initial
        
        # 目标函数权重
        self.w1 = 0.001   # 资金流方差权重
        self.w2 = 1.0     # 路径冗余度权重
        self.w3 = 0.1     # 信用成本权重
        
        # 拓扑修改参数
        self.N = 3
        
        # 存储优化历史
        self.history = []
        
    def calculate_flow_variance(self, G):
        """目标1：资金流方差（归一化）"""
        flows = []
        for u, v, data in G.edges(data=True):
            flows.append(data.get('actual_flow', 0))
        
        if not flows:
            return 0.0
        
        flows = np.array(flows)
        mean_flow = np.mean(flows)
        if mean_flow > 0:
            variance = np.var(flows) / (mean_flow ** 2)
        else:
            variance = np.var(flows)
        
        return variance
    
    def calculate_path_redundancy(self, G):
        """目标2：路径冗余度"""
        if G.number_of_nodes() == 0:
            return 0.0
        
        total_degree = 0
        total_weight = 0
        
        for node in G.nodes():
            if node in self.topsis_scores:
                importance = self.topsis_scores.get(node, 0.01)
            else:
                importance = 0.01
            
            degree = G.degree(node)
            total_degree += degree * importance
            total_weight += importance
        
        if total_weight == 0:
            return 0.0
        
        return total_degree / total_weight
    
    def calculate_credit_cost(self, G):
        """目标3：信用成本（单位流量成本）"""
        total_cost = 0.0
        total_flow = 0.0
        
        for u, v, data in G.edges(data=True):
            flow = data.get('actual_flow', 0)
            weight = data.get('weight', 1.0)
            total_cost += flow * weight
            total_flow += flow
        
        if total_flow > 0:
            return total_cost / total_flow
        return total_cost
    
    def calculate_capacity_violation_penalty(self, G):
        """
        容量约束惩罚函数（固定系数）
        目标函数必须在整个优化过程中保持稳定
        """
        total_overcap = 0.0
        
        for u, v, data in G.edges(data=True):
            actual = data.get('actual_flow', 0)
            capacity = data.get('capacity', 0)
            if actual > capacity:
                total_overcap += (actual - capacity)
        
        # 固定系数，不随温度变化
        penalty = total_overcap * self.penalty_current
        
        return penalty
    
    def calculate_fitness(self, G):
        """计算综合适应度函数"""
        variance = self.calculate_flow_variance(G)
        redundancy = self.calculate_path_redundancy(G)
        credit_cost = self.calculate_credit_cost(G)
        penalty = self.calculate_capacity_violation_penalty(G)
        
        fitness = (self.w1 * variance) \
                  - (self.w2 * redundancy) \
                  + (self.w3 * credit_cost) \
                  + penalty
        
        return fitness, variance, redundancy, credit_cost, penalty
    
    # ==========================================
    # 邻域操作：流量调整
    # ==========================================
    def _reroute_operation(self, G):
        """
        重路由操作：将资金从超载链路转移到其他链路
        """
        # 找出所有超载链路，按超载金额排序
        overloaded = []
        for u, v, data in G.edges(data=True):
            actual = data.get('actual_flow', 0)
            capacity = data.get('capacity', 0)
            if actual > capacity and capacity > 0:
                overflow = actual - capacity
                overloaded.append((u, v, actual, capacity, overflow))
        
        if not overloaded:
            return G, None
        
        # 优先处理超载最严重的链路
        overloaded.sort(key=lambda x: x[4], reverse=True)
        u, v, actual, capacity, overflow = overloaded[0]
        
        # 寻找所有从u出发的其他链路作为接收方
        candidates = []
        for u2, v2, data2 in G.edges(data=True):
            if u2 == u and v2 != v:
                actual2 = data2.get('actual_flow', 0)
                cap2 = data2.get('capacity', 0)
                if cap2 > 0:
                    avail = cap2 - actual2
                    if avail > 0:
                        candidates.append((v2, avail, actual2, cap2))
        
        if not candidates:
            return G, None
        
        # 按剩余容量排序
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        # 尝试转移全部超载量
        remaining = overflow
        transferred = 0
        
        for alt_v, avail, actual2, cap2 in candidates:
            if remaining <= 0:
                break
            
            shift = min(remaining, avail)
            if shift > 0:
                G[u][alt_v]['actual_flow'] += shift
                remaining -= shift
                transferred += shift
        
        if transferred > 0:
            G[u][v]['actual_flow'] -= transferred
            move_record = ('reroute', u, v, transferred)
            return G, move_record
        
        return G, None
    
    def _writeoff_operation(self, G):
        """
        砍单操作：直接减少超载链路的资金
        模拟现实中的债务重组或坏账核销
        """
        # 找出所有超载链路
        overloaded = []
        for u, v, data in G.edges(data=True):
            actual = data.get('actual_flow', 0)
            capacity = data.get('capacity', 0)
            if actual > capacity:
                overloaded.append((u, v, actual, capacity))
        
        if not overloaded:
            return G, None
        
        # 按超载金额排序
        overloaded.sort(key=lambda x: x[2] - x[3], reverse=True)
        u, v, actual, capacity = overloaded[0]
        overflow = actual - capacity
        
        # 砍单比例：10% - 50%
        writeoff_ratio = random.uniform(0.1, 0.5)
        writeoff_amount = overflow * writeoff_ratio
        
        # 执行砍单
        new_flow = actual - writeoff_amount
        G[u][v]['actual_flow'] = max(0, new_flow)
        
        move_record = ('writeoff', u, v, writeoff_amount)
        return G, move_record
    
    # ==========================================
    # 邻域操作：拓扑修改（基于原论文）
    # ==========================================
    def _construct_new_edges_operation(self, G):
        """
        新增边操作：为超载链路开辟新渠道
        对应原论文的 CONSTRUCTNEWEDGES
        """
        # 找出超载最严重的链路
        overloaded = []
        for u, v, data in G.edges(data=True):
            actual = data.get('actual_flow', 0)
            capacity = data.get('capacity', 0)
            if actual > capacity and capacity > 0:
                overloaded.append((u, v, actual - capacity))
        
        if not overloaded:
            return G, None
        
        overloaded.sort(key=lambda x: x[2], reverse=True)
        u, v, overflow = overloaded[0]
        
        # 寻找高重要性节点作为新贸易伙伴
        candidates = []
        for node, score in self.topsis_scores.items():
            if node != u and node != v:
                # 检查是否已有边
                if not G.has_edge(u, node):
                    candidates.append((node, score))
        
        if not candidates:
            return G, None
        
        # 选择重要性最高的节点
        candidates.sort(key=lambda x: x[1], reverse=True)
        new_partner = candidates[0][0]
        
        # 创建新边
        new_capacity = max(overflow * 0.5, 100.0)
        transfer_amount = min(overflow, new_capacity)
        
        G.add_edge(u, new_partner, 
                   edge_type='new_channel',
                   base_flow=0,
                   actual_flow=transfer_amount,
                   capacity=new_capacity,
                   weight=0.05,
                   risk_mean=0.1,
                   is_virtual=False)
        
        # 从原链路转移资金
        G[u][v]['actual_flow'] -= transfer_amount
        
        move_record = ('new_edge', u, new_partner, new_capacity)
        return G, move_record
    
    def _delete_low_importance_operation(self, G):
        """
        删除低重要性节点
        对应原论文的 SELECTLOWIMPORTANCENODES + DELETE NODES
        """
        # 找出所有核心企业节点
        core_nodes = [n for n, attrs in G.nodes(data=True) 
                      if attrs.get('node_type') == 'CoreEnterprise']
        
        if len(core_nodes) < 5:
            return G, None
        
        # 按TOPSIS得分排序
        node_scores = [(n, self.topsis_scores.get(n, 0)) for n in core_nodes]
        node_scores.sort(key=lambda x: x[1])
        
        # 选择得分最低的节点
        delete_count = max(1, int(len(node_scores) * 0.05))
        nodes_to_delete = [n for n, s in node_scores[:delete_count]]
        
        # 记录被删除节点的关联资金
        deleted_flows = []
        for node in nodes_to_delete:
            for u, v in list(G.edges()):
                if u == node or v == node:
                    flow = G[u][v].get('actual_flow', 0)
                    deleted_flows.append(flow)
        
        # 删除节点
        for node in nodes_to_delete:
            G.remove_node(node)
        
        if deleted_flows:
            move_record = ('delete_nodes', len(nodes_to_delete), sum(deleted_flows))
        else:
            move_record = ('delete_nodes', len(nodes_to_delete), 0)
        
        return G, move_record
    
    def _rebalance_operation(self, G):
        """
        流量再平衡：调整链路间资金分配
        """
        edges = list(G.edges())
        if not edges:
            return G, None
        
        u, v = random.choice(edges)
        current_flow = G[u][v].get('actual_flow', 0)
        
        if current_flow <= 0:
            return G, None
        
        # 允许向上或向下调整（20%以内）
        adjustment_ratio = random.uniform(-0.2, 0.2)
        new_flow = current_flow * (1 + adjustment_ratio)
        new_flow = max(0, new_flow)
        
        capacity = G[u][v].get('capacity', 0)
        
        # 只有增加时需要检查容量
        if new_flow > current_flow:
            if capacity > 0 and new_flow > capacity * 1.1:
                return G, None
        
        G[u][v]['actual_flow'] = new_flow
        move_record = ('rebalance', u, v, current_flow, new_flow)
        return G, move_record
    
    def get_neighborhood_solution(self, current_G):
        """
        产生邻域解（五种操作）：
        1. 重路由（35%）：资金转移
        2. 砍单（15%）：减少资金
        3. 新增边（25%）：开辟新渠道（拓扑修改）
        4. 删除节点（15%）：淘汰低效企业（拓扑修改）
        5. 再平衡（10%）：平滑方差
        """
        new_G = copy.deepcopy(current_G)
        
        op_type = random.choices(
            ['reroute', 'writeoff', 'new_edge', 'delete_node', 'rebalance'],
            weights=[0.35, 0.15, 0.25, 0.15, 0.10], k=1
        )[0]
        
        if op_type == 'reroute':
            return self._reroute_operation(new_G)
        elif op_type == 'writeoff':
            return self._writeoff_operation(new_G)
        elif op_type == 'new_edge':
            return self._construct_new_edges_operation(new_G)
        elif op_type == 'delete_node':
            return self._delete_low_importance_operation(new_G)
        else:
            return self._rebalance_operation(new_G)
    
    def optimize(self):
        """
        执行优化主循环
        对应原论文 Algorithm 1
        关键修正：惩罚系数固定，不随温度变化
        """
        current_G = self.G
        current_fitness, current_var, current_red, current_cost, current_pen = self.calculate_fitness(current_G)
        
        best_G = copy.deepcopy(current_G)
        best_fitness = current_fitness
        best_pen = current_pen
        
        T = self.T_init
        iteration = 0
        
        # 统计初始超载情况
        init_violations, init_overcap, _, _ = count_overloaded_edges(current_G)
        
        self.history.append({
            'iter': 0, 'fitness': current_fitness, 'variance': current_var,
            'redundancy': current_red, 'cost': current_cost, 'penalty': current_pen, 
            'temperature': T, 'violations': init_violations, 'overcap': init_overcap,
            'nodes': current_G.number_of_nodes(), 'edges': current_G.number_of_edges()
        })
        
        print(f"\n{'='*70}")
        print(f" ISA-TS 优化启动（固定目标函数）")
        print(f"{'='*70}")
        print(f"初始状态:")
        print(f"  Fitness: {current_fitness:.4f}")
        print(f"  资金流方差: {current_var:.4f}")
        print(f"  路径冗余度: {current_red:.4f}")
        print(f"  信用成本: {current_cost:.4f}")
        print(f"  容量惩罚: {current_pen:.4f}")
        print(f"  超载边: {init_violations} | 超载资金: ${init_overcap:,.0f}")
        print(f"  网络规模: {current_G.number_of_nodes()} 节点, {current_G.number_of_edges()} 边")
        
        while T > self.T_min and iteration < self.max_iter:
            # 关键修正：不更新惩罚系数
            # 目标函数在整个优化过程中保持稳定
            
            # 内层循环
            for _ in range(50):
                new_G, move = self.get_neighborhood_solution(current_G)
                
                if move is None:
                    continue
                
                if move in self.tabu_list:
                    continue
                
                new_fitness, new_var, new_red, new_cost, new_pen = self.calculate_fitness(new_G)
                delta = new_fitness - current_fitness
                
                if delta < 0:
                    # 接受更优解
                    current_G = new_G
                    current_fitness = new_fitness
                    current_var = new_var
                    current_red = new_red
                    current_cost = new_cost
                    current_pen = new_pen
                    self.tabu_list.append(move)
                    
                    if new_fitness < best_fitness:
                        best_G = copy.deepcopy(new_G)
                        best_fitness = new_fitness
                        best_pen = new_pen
                        
                else:
                    # 以一定概率接受劣质解（跳出局部最优）
                    try:
                        accept_prob = np.exp(-delta / (T + 1e-10))
                        accept_prob = min(accept_prob, 0.5)
                    except OverflowError:
                        accept_prob = 0.0
                    
                    if random.random() < accept_prob:
                        current_G = new_G
                        current_fitness = new_fitness
                        current_var = new_var
                        current_red = new_red
                        current_cost = new_cost
                        current_pen = new_pen
                        self.tabu_list.append(move)
            
            T *= self.alpha
            iteration += 1
            
            # 统计当前超载情况
            violations, total_overcap, _, _ = count_overloaded_edges(current_G)
            
            self.history.append({
                'iter': iteration, 'fitness': current_fitness, 'variance': current_var,
                'redundancy': current_red, 'cost': current_cost, 'penalty': current_pen, 
                'temperature': T, 'violations': violations, 'overcap': total_overcap,
                'nodes': current_G.number_of_nodes(), 'edges': current_G.number_of_edges()
            })
            
            if iteration % 20 == 0:
                print(f"\n🔥 第 {iteration:03d} 代 | 温度: {T:.2f} | "
                      f"Fitness: {current_fitness:.4f} | 惩罚: {current_pen:.4f} | "
                      f"超载边: {violations} | 超载资金: ${total_overcap:,.0f} | "
                      f"节点: {current_G.number_of_nodes()}")
        
        # 最终统计
        final_violations, final_overcap, _, _ = count_overloaded_edges(best_G)
        
        print(f"\n{'='*70}")
        print(f"ISA-TS 优化完成！")
        print(f"{'='*70}")
        print(f"最终状态:")
        print(f"  Fitness: {best_fitness:.4f}")
        print(f"  容量惩罚: {best_pen:.4f}")
        print(f"  超载边: {final_violations} | 超载资金: ${final_overcap:,.0f}")
        print(f"  网络规模: {best_G.number_of_nodes()} 节点, {best_G.number_of_edges()} 边")
        
        return best_G, best_fitness, self.history


def print_optimization_report(initial_G, optimized_G):
    """生成优化前后对比报告"""
    init_v, init_o, init_bc, init_ba = count_overloaded_edges(initial_G)
    final_v, final_o, final_bc, final_ba = count_overloaded_edges(optimized_G)
    
    print("\n" + "=" * 70)
    print("ISA-TS 优化成果报告")
    print("=" * 70)
    print(f"{'指标':<25} {'优化前':>15} {'优化后':>15} {'改善':>15}")
    print("-" * 70)
    print(f"{'超载边数':<25} {init_v:>15} {final_v:>15} {init_v - final_v:>+15}")
    print(f"{'超载资金总额':<25} ${init_o:>14,.0f} ${final_o:>14,.0f} ${init_o - final_o:>+14,.0f}")
    print(f"{'网络节点数':<25} {initial_G.number_of_nodes():>15} {optimized_G.number_of_nodes():>15} {optimized_G.number_of_nodes() - initial_G.number_of_nodes():>+15}")
    print(f"{'网络边数':<25} {initial_G.number_of_edges():>15} {optimized_G.number_of_edges():>15} {optimized_G.number_of_edges() - initial_G.number_of_edges():>+15}")
    
    if init_v > 0:
        reduction_rate = (init_v - final_v) / init_v * 100
        print(f"{'超载边下降率':<25} -{reduction_rate:>14.1f}%")
    
    if init_o > 0:
        fund_reduction = (init_o - final_o) / init_o * 100
        print(f"{'超载资金下降率':<25} -{fund_reduction:>14.1f}%")
    
    print("=" * 70)


# ==========================================
# 主执行流程
# ==========================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 加载图网络数据
    graph_file = os.path.join(script_dir, "supply_chain_pipeline_output.pkl")
    if not os.path.exists(graph_file):
        print("错误: 找不到网络数据文件")
        print(f"请确认文件路径: {graph_file}")
        exit(1)
    
    with open(graph_file, 'rb') as f:
        graph_data = pickle.load(f)
    fine_graphs = graph_data['fine_graphs']
    G_week1 = fine_graphs[0]
    
    # 加载 TOPSIS 得分
    topsis_file = os.path.join(script_dir, "entropy_topsis_results.pkl")
    if not os.path.exists(topsis_file):
        print("错误: 找不到 TOPSIS 结果文件")
        print(f"请确认文件路径: {topsis_file}")
        exit(1)
    
    with open(topsis_file, 'rb') as f:
        topsis_data = pickle.load(f)
    topsis_scores = topsis_data['scores']
    
    print("=" * 70)
    print("⚔️ ISA-TS 资金流优化分配引擎（最终稳定版）")
    print(f"网络规模: {G_week1.number_of_nodes()} 节点, {G_week1.number_of_edges()} 边")
    print(f"节点重要性得分: {len(topsis_scores)} 个核心企业")
    print("=" * 70)
    
    # 运行优化器
    optimizer = ISATSOptimizer(
        G_week1, 
        topsis_scores,
        T_init=2000.0,
        T_min=0.1,
        alpha=0.95,
        tabu_size=50,
        max_iter=500
    )
    
    optimized_G, best_fitness, history = optimizer.optimize()
    
    # 生成报告
    print_optimization_report(G_week1, optimized_G)
    
    # 保存优化结果
    output_file = os.path.join(script_dir, "optimized_graph_week1.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump({
            'optimized_graph': optimized_G,
            'initial_graph': G_week1,
            'history': history,
            'best_fitness': best_fitness
        }, f)
    
    print(f"\n优化后网络已保存至: {output_file}")
    print(f"优化历史已保存，共 {len(history)} 次迭代")