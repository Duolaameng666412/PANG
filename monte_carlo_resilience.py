"""
蒙特卡洛压力测试与韧性评分
对应论文 8.1-8.2 节

测试场景：
1. 节点失效（核心企业破产）
2. 边失效（贸易渠道中断）
3. 区域失效（分销中心瘫痪）
"""

import os
import pickle
import copy
import random
import numpy as np
import networkx as nx
import sys
from collections import defaultdict
import time

# ===================================================================
# 防御性编程：解决 Pickle 加载时的 __main__ 命名空间冲突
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


def calculate_total_flow(G):
    """计算网络总资金流"""
    total = 0.0
    for u, v, data in G.edges(data=True):
        total += data.get('actual_flow', 0)
    return total


def redistribute_flow_after_failure(G, failed_nodes=None, failed_edges=None):
    """
    失效后的资金流重分配
    模拟 Dijkstra + 容量约束分配（对应原论文 4.1.4 节）
    """
    G_failed = copy.deepcopy(G)
    
    # 1. 删除失效节点和边
    if failed_nodes:
        for node in failed_nodes:
            if node in G_failed:
                G_failed.remove_node(node)
    
    if failed_edges:
        for u, v in failed_edges:
            if G_failed.has_edge(u, v):
                G_failed.remove_edge(u, v)
    
    if G_failed.number_of_nodes() == 0:
        return G_failed, 0.0
    
    # 2. 重新分配资金流（最短路径优先 + 容量约束）
    # 获取所有源节点和需要重新分配的流
    original_edges = list(G.edges(data=True))
    
    # 记录哪些边被删除了
    removed_edges_set = set()
    if failed_edges:
        removed_edges_set = set(failed_edges)
    
    # 对于每条被删除的边，尝试寻找替代路径
    for u, v, data in original_edges:
        # 检查这条边是否受影响
        edge_key = (u, v)
        is_removed = False
        
        if failed_nodes:
            if u in failed_nodes or v in failed_nodes:
                is_removed = True
        
        if edge_key in removed_edges_set:
            is_removed = True
        
        if not is_removed:
            continue
        
        # 获取需要重分配的资金流
        flow_to_redistribute = data.get('actual_flow', 0)
        if flow_to_redistribute <= 0:
            continue
        
        # 寻找替代路径（从u到v）
        try:
            # 使用 Dijkstra 找最短路径（按权重）
            path = nx.shortest_path(G_failed, source=u, target=v, weight='weight')
            
            # 检查路径容量
            path_capacity = float('inf')
            for i in range(len(path) - 1):
                pu, pv = path[i], path[i + 1]
                if G_failed.has_edge(pu, pv):
                    cap = G_failed[pu][pv].get('capacity', 0)
                    actual = G_failed[pu][pv].get('actual_flow', 0)
                    avail = cap - actual
                    path_capacity = min(path_capacity, avail)
            
            # 分配资金流
            if path_capacity > 0:
                assignable = min(flow_to_redistribute, path_capacity)
                for i in range(len(path) - 1):
                    pu, pv = path[i], path[i + 1]
                    G_failed[pu][pv]['actual_flow'] = G_failed[pu][pv].get('actual_flow', 0) + assignable
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            # 无替代路径，资金流损失
            pass
    
    return G_failed, calculate_total_flow(G_failed)


# ==========================================
# 场景A：随机节点失效（核心企业破产）
# ==========================================
def scenario_node_failure(G, importance_scores, failure_rate, n_simulations=100):
    """
    场景A：随机节点失效
    按重要性得分加权随机选择失效节点
    """
    results = []
    core_nodes = [n for n, attrs in G.nodes(data=True) 
                  if attrs.get('node_type') == 'CoreEnterprise']
    
    if not core_nodes:
        return results
    
    for sim in range(n_simulations):
        # 按重要性得分加权选择失效节点
        n_failures = max(1, int(len(core_nodes) * failure_rate))
        
        # 获取权重（重要性得分越高，越容易被选为失效节点？）
        # 在压力测试中，我们按重要性排序，测试最坏情况
        # 这里采用两种策略：随机加权 或 最坏情况
        weights = [importance_scores.get(n, 0.01) for n in core_nodes]
        
        # 按权重选择（高重要性节点更容易失效，模拟"大而不倒"的风险）
        if sum(weights) > 0:
            failed_nodes = random.choices(core_nodes, weights=weights, k=min(n_failures, len(core_nodes)))
        else:
            failed_nodes = random.sample(core_nodes, min(n_failures, len(core_nodes)))
        
        # 重分配资金流
        G_failed, remaining_flow = redistribute_flow_after_failure(G, failed_nodes=failed_nodes)
        
        # 统计结果
        violations, overcap = count_overloaded_edges(G_failed)
        results.append({
            'simulation': sim,
            'failure_rate': failure_rate,
            'n_failures': len(failed_nodes),
            'remaining_flow': remaining_flow,
            'flow_survival_rate': remaining_flow / calculate_total_flow(G) if calculate_total_flow(G) > 0 else 0,
            'violations': violations,
            'overcap': overcap,
            'failed_nodes': failed_nodes
        })
    
    return results


# ==========================================
# 场景B：随机边失效（贸易渠道中断）
# ==========================================
def scenario_edge_failure(G, importance_scores, failure_rate, n_simulations=100):
    """
    场景B：随机边失效
    优先选择重要性高的边（连接高重要性节点的边）
    """
    results = []
    edges = list(G.edges())
    
    if not edges:
        return results
    
    for sim in range(n_simulations):
        n_failures = max(1, int(len(edges) * failure_rate))
        
        # 计算每条边的权重（基于两端节点的重要性）
        edge_weights = []
        for u, v in edges:
            w_u = importance_scores.get(u, 0.01)
            w_v = importance_scores.get(v, 0.01)
            edge_weights.append(w_u + w_v)
        
        # 按权重选择失效边
        if sum(edge_weights) > 0:
            failed_edges = random.choices(edges, weights=edge_weights, k=min(n_failures, len(edges)))
        else:
            failed_edges = random.sample(edges, min(n_failures, len(edges)))
        
        # 重分配资金流
        G_failed, remaining_flow = redistribute_flow_after_failure(G, failed_edges=failed_edges)
        
        results.append({
            'simulation': sim,
            'failure_rate': failure_rate,
            'n_failures': len(failed_edges),
            'remaining_flow': remaining_flow,
            'flow_survival_rate': remaining_flow / calculate_total_flow(G) if calculate_total_flow(G) > 0 else 0,
            'violations': count_overloaded_edges(G_failed)[0],
            'failed_edges': failed_edges
        })
    
    return results


# ==========================================
# 场景C：区域失效（分销中心瘫痪）
# ==========================================
def scenario_region_failure(G, importance_scores, failure_rate, n_simulations=100):
    """
    场景C：区域失效
    按区域分组，随机选择区域使其所有关联边失效
    """
    results = []
    
    # 获取所有区域节点
    region_nodes = [n for n, attrs in G.nodes(data=True) 
                    if attrs.get('node_type') == 'DistributionHub']
    
    if not region_nodes:
        return results
    
    for sim in range(n_simulations):
        n_failures = max(1, int(len(region_nodes) * failure_rate))
        failed_regions = random.sample(region_nodes, min(n_failures, len(region_nodes)))
        
        # 收集与失效区域相关的所有边
        failed_edges = []
        for region in failed_regions:
            for u, v in G.edges():
                if u == region or v == region:
                    failed_edges.append((u, v))
        
        # 重分配资金流
        G_failed, remaining_flow = redistribute_flow_after_failure(G, failed_nodes=failed_regions, failed_edges=failed_edges)
        
        results.append({
            'simulation': sim,
            'failure_rate': failure_rate,
            'n_failures': len(failed_regions),
            'remaining_flow': remaining_flow,
            'flow_survival_rate': remaining_flow / calculate_total_flow(G) if calculate_total_flow(G) > 0 else 0,
            'violations': count_overloaded_edges(G_failed)[0],
            'failed_regions': failed_regions
        })
    
    return results


# ==========================================
# 韧性评分计算
# ==========================================
def calculate_resilience_score(results):
    """
    计算韧性评分 = 1000次模拟的平均流量存活率
    对应原论文公式 (19)-(20)
    """
    if not results:
        return 0.0, 0.0
    
    survival_rates = [r['flow_survival_rate'] for r in results]
    return np.mean(survival_rates), np.std(survival_rates)


# ==========================================
# 主执行流程
# ==========================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 70)
    print("蒙特卡洛压力测试与韧性评分")
    print("=" * 70)
    
    # 1. 加载优化前网络
    print("\n[加载] 读取优化前网络...")
    pipeline_file = os.path.join(script_dir, "supply_chain_pipeline_output.pkl")
    with open(pipeline_file, 'rb') as f:
        pipeline_data = pickle.load(f)
    G_original = pipeline_data['fine_graphs'][0]
    
    # 2. 加载优化后网络
    print("[加载] 读取优化后网络...")
    optimized_file = os.path.join(script_dir, "optimized_graph_week1.pkl")
    with open(optimized_file, 'rb') as f:
        optimized_data = pickle.load(f)
    G_optimized = optimized_data['optimized_graph']
    
    # 3. 加载节点重要性得分
    print("[加载] 读取节点重要性得分...")
    topsis_file = os.path.join(script_dir, "entropy_topsis_results.pkl")
    with open(topsis_file, 'rb') as f:
        topsis_data = pickle.load(f)
    importance_scores = topsis_data['scores']
    
    print(f"\n网络统计:")
    print(f"  优化前: {G_original.number_of_nodes()} 节点, {G_original.number_of_edges()} 边")
    print(f"  优化后: {G_optimized.number_of_nodes()} 节点, {G_optimized.number_of_edges()} 边")
    
    # ==========================================
    # 蒙特卡洛模拟配置
    # ==========================================
    failure_rates = [0.01, 0.05, 0.10]  # 1%, 5%, 10% 失效
    n_simulations = 100  # 每个场景100次模拟（可调整为1000）
    
    all_results = {
        'original': {},
        'optimized': {}
    }
    
    # ==========================================
    # 场景A：节点失效测试
    # ==========================================
    print("\n" + "=" * 70)
    print("场景A：节点失效测试（核心企业破产）")
    print("=" * 70)
    
    for rate in failure_rates:
        print(f"\n  失效率 {rate*100:.0f}%...")
        
        # 优化前网络
        results_orig = scenario_node_failure(G_original, importance_scores, rate, n_simulations)
        rs_orig, std_orig = calculate_resilience_score(results_orig)
        
        # 优化后网络
        results_opt = scenario_node_failure(G_optimized, importance_scores, rate, n_simulations)
        rs_opt, std_opt = calculate_resilience_score(results_opt)
        
        all_results['original'][f'node_{rate}'] = results_orig
        all_results['optimized'][f'node_{rate}'] = results_opt
        
        print(f"    优化前: 韧性评分 = {rs_orig:.2%} (±{std_orig:.2%})")
        print(f"    优化后: 韧性评分 = {rs_opt:.2%} (±{std_opt:.2%})")
        print(f"    改善: +{(rs_opt - rs_orig)*100:.1f} 百分点")
    
    # ==========================================
    # 场景B：边失效测试
    # ==========================================
    print("\n" + "=" * 70)
    print("场景B：边失效测试（贸易渠道中断）")
    print("=" * 70)
    
    for rate in failure_rates:
        print(f"\n  失效率 {rate*100:.0f}%...")
        
        results_orig = scenario_edge_failure(G_original, importance_scores, rate, n_simulations)
        rs_orig, std_orig = calculate_resilience_score(results_orig)
        
        results_opt = scenario_edge_failure(G_optimized, importance_scores, rate, n_simulations)
        rs_opt, std_opt = calculate_resilience_score(results_opt)
        
        all_results['original'][f'edge_{rate}'] = results_orig
        all_results['optimized'][f'edge_{rate}'] = results_opt
        
        print(f"    优化前: 韧性评分 = {rs_orig:.2%} (±{std_orig:.2%})")
        print(f"    优化后: 韧性评分 = {rs_opt:.2%} (±{std_opt:.2%})")
        print(f"    改善: +{(rs_opt - rs_orig)*100:.1f} 百分点")
    
    # ==========================================
    # 场景C：区域失效测试
    # ==========================================
    print("\n" + "=" * 70)
    print("场景C：区域失效测试（分销中心瘫痪）")
    print("=" * 70)
    
    for rate in failure_rates:
        print(f"\n  失效率 {rate*100:.0f}%...")
        
        results_orig = scenario_region_failure(G_original, importance_scores, rate, n_simulations)
        rs_orig, std_orig = calculate_resilience_score(results_orig)
        
        results_opt = scenario_region_failure(G_optimized, importance_scores, rate, n_simulations)
        rs_opt, std_opt = calculate_resilience_score(results_opt)
        
        all_results['original'][f'region_{rate}'] = results_orig
        all_results['optimized'][f'region_{rate}'] = results_opt
        
        print(f"    优化前: 韧性评分 = {rs_orig:.2%} (±{std_orig:.2%})")
        print(f"    优化后: 韧性评分 = {rs_opt:.2%} (±{std_opt:.2%})")
        print(f"    改善: +{(rs_opt - rs_orig)*100:.1f} 百分点")
    
    # ==========================================
    # 生成最终报告
    # ==========================================
    print("\n" + "=" * 70)
    print("蒙特卡洛压力测试最终报告")
    print("=" * 70)
    print(f"{'场景':<20} {'失效率':<10} {'优化前韧性':<15} {'优化后韧性':<15} {'改善':<15}")
    print("-" * 70)
    
    for rate in failure_rates:
        # 节点失效
        orig_rs_node, _ = calculate_resilience_score(all_results['original'].get(f'node_{rate}', []))
        opt_rs_node, _ = calculate_resilience_score(all_results['optimized'].get(f'node_{rate}', []))
        print(f"{'节点失效':<20} {rate*100:>5.0f}%      {orig_rs_node:>10.2%}     {opt_rs_node:>10.2%}     {opt_rs_node - orig_rs_node:>+10.1%}")
        
        # 边失效
        orig_rs_edge, _ = calculate_resilience_score(all_results['original'].get(f'edge_{rate}', []))
        opt_rs_edge, _ = calculate_resilience_score(all_results['optimized'].get(f'edge_{rate}', []))
        print(f"{'边失效':<20} {rate*100:>5.0f}%      {orig_rs_edge:>10.2%}     {opt_rs_edge:>10.2%}     {opt_rs_edge - orig_rs_edge:>+10.1%}")
        
        # 区域失效
        orig_rs_region, _ = calculate_resilience_score(all_results['original'].get(f'region_{rate}', []))
        opt_rs_region, _ = calculate_resilience_score(all_results['optimized'].get(f'region_{rate}', []))
        print(f"{'区域失效':<20} {rate*100:>5.0f}%      {orig_rs_region:>10.2%}     {opt_rs_region:>10.2%}     {opt_rs_region - orig_rs_region:>+10.1%}")
        print("-" * 70)
    
    # ==========================================
    # 保存结果
    # ==========================================
    output_file = os.path.join(script_dir, "resilience_results.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump({
            'original_graph': G_original,
            'optimized_graph': G_optimized,
            'importance_scores': importance_scores,
            'failure_rates': failure_rates,
            'results': all_results,
            'n_simulations': n_simulations
        }, f)
    
    print(f"\n完整结果已保存至: {output_file}")
    
    # 生成论文表格
    print("\n" + "=" * 70)
    print("表格")
    print("=" * 70)
    print("\n表：蒙特卡洛压力测试结果对比")
    print("-" * 70)
    print("| 场景 | 失效率 | 优化前韧性 | 优化后韧性 | 改善 |")
    print("|------|--------|------------|------------|------|")
    for rate in failure_rates:
        orig_rs_node, _ = calculate_resilience_score(all_results['original'].get(f'node_{rate}', []))
        opt_rs_node, _ = calculate_resilience_score(all_results['optimized'].get(f'node_{rate}', []))
        print(f"| 节点失效 | {rate*100:.0f}% | {orig_rs_node:.1%} | {opt_rs_node:.1%} | +{(opt_rs_node - orig_rs_node)*100:.1f}% |")
        
        orig_rs_edge, _ = calculate_resilience_score(all_results['original'].get(f'edge_{rate}', []))
        opt_rs_edge, _ = calculate_resilience_score(all_results['optimized'].get(f'edge_{rate}', []))
        print(f"| 边失效 | {rate*100:.0f}% | {orig_rs_edge:.1%} | {opt_rs_edge:.1%} | +{(opt_rs_edge - orig_rs_edge)*100:.1f}% |")
        
        orig_rs_region, _ = calculate_resilience_score(all_results['original'].get(f'region_{rate}', []))
        opt_rs_region, _ = calculate_resilience_score(all_results['optimized'].get(f'region_{rate}', []))
        print(f"| 区域失效 | {rate*100:.0f}% | {orig_rs_region:.1%} | {opt_rs_region:.1%} | +{(opt_rs_region - orig_rs_region)*100:.1f}% |")
    
    print("\n" + "=" * 70)
    print("=" * 70)
    print("产出文件:")
    print("  1. supply_chain_pipeline_output.pkl  - 原始时序图（162周）")
    print("  2. entropy_topsis_results.pkl        - 节点重要性得分")
    print("  3. optimized_graph_week1.pkl         - 优化后网络（无超载）")
    print("  4. resilience_results.pkl            - 蒙特卡洛压力测试结果")
    print("=" * 70)