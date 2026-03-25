"""
时序演化可靠性分析
"""

import os
import pickle
import gzip
import numpy as np
import matplotlib.pyplot as plt
import sys
import gc
import hashlib
import json
import time
import random
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ===================================================================
# 环境补丁与配置
# ===================================================================
class SafeLabelEncoder: pass
class FeatureNormalizer: pass
setattr(sys.modules['__main__'], 'SafeLabelEncoder', SafeLabelEncoder)
setattr(sys.modules['__main__'], 'FeatureNormalizer', FeatureNormalizer)

# ===================================================================
# 实验配置
# ===================================================================
QUICK_TEST = False
USE_PARALLEL = False  # 按需加载模式下建议串行

if QUICK_TEST:
    ISA_ITER = 150
    MC_SIMS = 20
    SAMPLE_STEP = 20
else:
    ISA_ITER = 250
    MC_SIMS = 50
    SAMPLE_STEP = 10

FAILURE_TYPE = 'node'
FAILURE_RATE = 0.10
RANDOM_SEED = 42

print("=" * 70)
print("实验配置")
print("=" * 70)
print(f"  模式: {'快速测试' if QUICK_TEST else '完整实验'}")
print(f"  ISA迭代次数: {ISA_ITER}")
print(f"  蒙特卡洛模拟次数: {MC_SIMS}")
print(f"  抽样步长: {SAMPLE_STEP} 周")
print("=" * 70)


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


def get_graph_signature(G, params):
    """增强型图签名（防哈希碰撞）"""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    edges = sorted([(u, v) for u, v in G.edges()])[:5000]
    edge_hash = hashlib.md5(str(edges).encode()).hexdigest()[:12]
    param_str = f"f{params['failure_rate']}_s{params['mc_sims']}_i{params.get('isa_iter', 0)}_t{params['type']}"
    param_hash = hashlib.md5(param_str.encode()).hexdigest()[:8]
    return f"mc_{params['type']}_n{n_nodes}_e{n_edges}_{edge_hash}_{param_hash}.pkl.gz"


def run_monte_carlo_cached(G, params, cache_dir):
    """带缓存的蒙特卡洛模拟"""
    cache_key = get_graph_signature(G, params)
    cache_path = os.path.join(cache_dir, cache_key)
    
    if os.path.exists(cache_path):
        try:
            with gzip.open(cache_path, 'rb') as f:
                return pickle.load(f)
        except:
            pass
    
    from monte_carlo_resilience import scenario_node_failure, scenario_edge_failure, scenario_region_failure
    
    if params['type'] == 'node':
        results = scenario_node_failure(G, params['scores'], params['failure_rate'], params['mc_sims'])
    elif params['type'] == 'edge':
        results = scenario_edge_failure(G, params['scores'], params['failure_rate'], params['mc_sims'])
    else:
        results = scenario_region_failure(G, params['scores'], params['failure_rate'], params['mc_sims'])
    
    survival_rates = [r['flow_survival_rate'] for r in results]
    
    with gzip.open(cache_path, 'wb', compresslevel=6) as f:
        pickle.dump(survival_rates, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    return survival_rates


def calculate_resilience_score(survival_rates):
    if not survival_rates:
        return 0.0, 0.0
    return np.mean(survival_rates), np.std(survival_rates)


from isa_ts_optimizer import ISATSOptimizer


def process_week(week_idx, G_raw, topsis_scores, params, cache_dir):
    """处理单个周样本（不传递 verbose 参数）"""
    np.random.seed(RANDOM_SEED + week_idx)
    random.seed(RANDOM_SEED + week_idx)
    
    week_label = week_idx + 1
    orig_v, orig_o = count_overloaded_edges(G_raw)
    
    # ISA-TS 优化 - 不传递 verbose 参数
    optimizer = ISATSOptimizer(
        G_raw, topsis_scores,
        T_init=2000.0, T_min=0.1, alpha=0.95,
        tabu_size=50, max_iter=params['isa_iter']
    )
    G_opt, _, _ = optimizer.optimize()
    opt_v, opt_o = count_overloaded_edges(G_opt)
    
    # 蒙特卡洛模拟
    orig_params = {**params, 'type': FAILURE_TYPE, 'scores': topsis_scores}
    opt_params = {**params, 'type': FAILURE_TYPE, 'scores': topsis_scores}
    
    orig_survival = run_monte_carlo_cached(G_raw, orig_params, cache_dir)
    opt_survival = run_monte_carlo_cached(G_opt, opt_params, cache_dir)
    
    orig_rs, orig_std = calculate_resilience_score(orig_survival)
    opt_rs, opt_std = calculate_resilience_score(opt_survival)
    
    return {
        'week': week_label,
        'orig_resilience': orig_rs,
        'orig_resilience_std': orig_std,
        'opt_resilience': opt_rs,
        'opt_resilience_std': opt_std,
        'orig_violations': orig_v,
        'opt_violations': opt_v,
        'orig_overcap': orig_o,
        'opt_overcap': opt_o
    }


def load_week_graph(week_dir, week_idx):
    """按需加载单周图"""
    week_file = os.path.join(week_dir, f"graph_week_{week_idx:03d}.pkl")
    if not os.path.exists(week_file):
        raise FileNotFoundError(f"找不到文件: {week_file}")
    with open(week_file, 'rb') as f:
        return pickle.load(f)


def run_evolution_study():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    week_dir = os.path.join(script_dir, "weekly_graphs")
    cache_dir = os.path.join(script_dir, "mc_cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    print("=" * 70)
    print(" 时序演化可靠性分析")
    print("=" * 70)
    
    # 1. 检查分片数据是否存在
    if not os.path.exists(week_dir):
        print(f"\n❌ 错误: 找不到分片数据目录 {week_dir}")
        print("请先运行 data_pipeline.py 并启用分片保存功能")
        return
    
    # 2. 获取总周数
    week_files = [f for f in os.listdir(week_dir) if f.startswith("graph_week_")]
    total_weeks = len(week_files)
    print(f"\n[分片数据] 发现 {total_weeks} 周的独立图文件")
    
    # 3. 加载元数据
    meta_file = os.path.join(script_dir, "pipeline_meta.pkl")
    if os.path.exists(meta_file):
        with open(meta_file, 'rb') as f:
            meta = pickle.load(f)
        print(f"[元数据] 加载成功")
    else:
        print(f"[元数据] 未找到，将仅使用图数据")
        meta = {}
    
    # 4. 加载 TOPSIS 得分
    print("\n[加载] 读取节点重要性得分...")
    topsis_file = os.path.join(script_dir, "entropy_topsis_results.pkl")
    if not os.path.exists(topsis_file):
        print(f"错误: 找不到 {topsis_file}")
        return
    
    with open(topsis_file, 'rb') as f:
        topsis_data = pickle.load(f)
    topsis_scores = topsis_data['scores']
    print(f"  核心企业数: {len(topsis_scores)}")
    
    # 5. 抽样
    sample_indices = list(range(0, total_weeks, SAMPLE_STEP))
    if sample_indices[-1] != total_weeks - 1:
        sample_indices.append(total_weeks - 1)
    
    print(f"\n[抽样] 共 {len(sample_indices)} 个样本点（步长 {SAMPLE_STEP} 周）")
    sample_weeks_display = [i+1 for i in sample_indices[:10]]
    print(f"  抽样周次: {sample_weeks_display}{'...' if len(sample_indices) > 10 else ''}")
    
    # 6. 执行分析（按需加载）
    params = {'isa_iter': ISA_ITER, 'mc_sims': MC_SIMS, 'failure_rate': FAILURE_RATE}
    
    results = {
        'weeks': [],
        'orig_resilience': [], 'orig_resilience_std': [],
        'opt_resilience': [], 'opt_resilience_std': [],
        'orig_violations': [], 'opt_violations': [],
        'orig_overcap': [], 'opt_overcap': []
    }
    
    print(f"\n[执行] 时序演化分析（按需加载模式）...")
    print("-" * 100)
    print(f"{'周次':<8} | {'原始韧性':<12} | {'优化后韧性':<12} | {'改善':<10} | {'超载边变化':<15} | {'耗时'}")
    print("-" * 100)
    
    total_start = time.time()
    
    for idx, week_idx in enumerate(sample_indices):
        week_start = time.time()
        
        # 核心：只加载当前需要的这一周
        try:
            G_raw = load_week_graph(week_dir, week_idx)
        except FileNotFoundError as e:
            print(f"  Week {week_idx+1}: {e}")
            continue
        
        # 处理
        r = process_week(week_idx, G_raw, topsis_scores, params, cache_dir)
        
        # 记录结果
        results['weeks'].append(r['week'])
        results['orig_resilience'].append(r['orig_resilience'])
        results['orig_resilience_std'].append(r['orig_resilience_std'])
        results['opt_resilience'].append(r['opt_resilience'])
        results['opt_resilience_std'].append(r['opt_resilience_std'])
        results['orig_violations'].append(r['orig_violations'])
        results['opt_violations'].append(r['opt_violations'])
        results['orig_overcap'].append(r['orig_overcap'])
        results['opt_overcap'].append(r['opt_overcap'])
        
        diff = r['opt_resilience'] - r['orig_resilience']
        viol_change = r['orig_violations'] - r['opt_violations']
        week_time = time.time() - week_start
        
        print(f"Week {r['week']:<5} | {r['orig_resilience']:<11.1%} | "
              f"{r['opt_resilience']:<11.1%} | {diff:>+8.1%} | "
              f"{r['orig_violations']}→{r['opt_violations']} ({viol_change:>+3}) | {week_time:<6.1f}s")
        
        # 立即释放内存
        del G_raw
        gc.collect()
    
    total_time = time.time() - total_start
    print("-" * 100)
    print(f"总耗时: {total_time/60:.1f} 分钟 | 平均每周: {total_time/len(sample_indices):.1f} 秒")
    
    # 7. 汇总统计
    print("\n" + "=" * 70)
    print(" 时序演化分析汇总")
    print("=" * 70)
    
    avg_orig_rs = np.mean(results['orig_resilience'])
    avg_opt_rs = np.mean(results['opt_resilience'])
    print(f"平均原始韧性: {avg_orig_rs:.1%}")
    print(f"平均优化后韧性: {avg_opt_rs:.1%}")
    print(f"平均改善: {(avg_opt_rs - avg_orig_rs)*100:+.1f} 百分点")
    
    weeks_zero = sum(1 for v in results['opt_violations'] if v == 0)
    print(f"超载完全消除的周数: {weeks_zero}/{len(results['weeks'])} ({weeks_zero/len(results['weeks'])*100:.1f}%)")
    
    # 8. 绘图
    print("\n[绘图] 生成论文级图表...")
    plot_results(results, script_dir)
    
    # 9. 保存结果
    output_file = os.path.join(script_dir, "temporal_evolution_results.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n结果已保存至: {output_file}")
    print("\n 时序演化分析完成！")


def plot_results(results, output_dir):
    """绘图函数"""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    
    weeks = results['weeks']
    all_rs = results['orig_resilience'] + results['opt_resilience']
    y_min = max(0.0, min(all_rs) - 0.08)
    y_max = min(1.0, max(all_rs) + 0.02)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(weeks, results['orig_resilience'], 'o-', color='#6c6c6c', linewidth=1.5, label='Baseline')
    ax1.plot(weeks, results['opt_resilience'], 's-', color='#c44e52', linewidth=2, label='ISA-TS')
    ax1.fill_between(weeks, results['orig_resilience'], results['opt_resilience'],
                     where=(np.array(results['opt_resilience']) > np.array(results['orig_resilience'])),
                     color='#2c7fb8', alpha=0.25, label='Improvement')
    ax1.set_xlabel('Time (Weeks)')
    ax1.set_ylabel('Resilience Score')
    ax1.set_title(f'Resilience Evolution ({FAILURE_RATE*100:.0f}% {FAILURE_TYPE} failure)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(y_min, y_max)
    
    width = 5
    ax2.bar([w - width/2 for w in weeks], results['orig_violations'], width=width, color='#6c6c6c', alpha=0.6, label='Baseline')
    ax2.bar([w + width/2 for w in weeks], results['opt_violations'], width=width, color='#c44e52', alpha=0.8, label='ISA-TS')
    ax2.set_xlabel('Time (Weeks)')
    ax2.set_ylabel('Overloaded Edges')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_temporal_evolution.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'fig_temporal_evolution.pdf'), bbox_inches='tight')
    print("  图表已保存")
    plt.show()


if __name__ == "__main__":
    run_evolution_study()