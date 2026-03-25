"""
Entropy-TOPSIS 节点重要性评估
内容：
1. 对数平抑（Log-Transform）削弱体量霸权
2. 精简指标，避免多重共线性
3. 重定义输出语义：系统性重要节点 vs 信用资质
4. 修复双重对数陷阱：图数据保持原始值，算法内部做变换
"""

import pandas as pd
import numpy as np
import pickle
import os

# ==========================================
# 定义 SafeLabelEncoder 类（供 pickle 反序列化使用）
# ==========================================
class SafeLabelEncoder:
    """支持动态扩展的标签编码器"""
    def __init__(self):
        self.classes_ = np.array([])
        self.class_to_idx = {}
    
    def fit(self, labels):
        self.classes_ = np.unique(labels)
        self.class_to_idx = {label: idx for idx, label in enumerate(self.classes_)}
        return self
    
    def transform(self, labels):
        result = []
        for label in labels:
            if label in self.class_to_idx:
                result.append(self.class_to_idx[label])
            else:
                new_idx = len(self.classes_)
                self.classes_ = np.append(self.classes_, label)
                self.class_to_idx[label] = new_idx
                result.append(new_idx)
        return np.array(result)
    
    def fit_transform(self, labels):
        self.fit(labels)
        return self.transform(labels)


# ==========================================
# 定义 FeatureNormalizer 类（供 pickle 反序列化使用）
# ==========================================
class FeatureNormalizer:
    """特征标准化器"""
    def __init__(self):
        self.scaler = None
        self.feature_names = []
        self.feature_stats = {}
    
    def fit_transform(self, graphs):
        return graphs


# ==========================================
# Entropy-TOPSIS 评估器
# ==========================================
class EntropyTOPSIS:
    def __init__(self, benefit_features, cost_features):
        """
        初始化 TOPSIS 评估器
        
        Args:
            benefit_features: 正向指标列表（越大越好）
            cost_features: 负向指标列表（越小越好）
        """
        self.benefit_features = benefit_features
        self.cost_features = cost_features
        self.all_features = benefit_features + cost_features
        self.weights = None  # 初始化权重属性
        
    def _normalize(self, X):
        """向量归一化"""
        norms = np.sqrt((X ** 2).sum(axis=0))
        norms = np.where(norms == 0, 1, norms)
        return X / norms
    
    def _entropy_weight(self, X):
        """熵权法计算权重"""
        m, n = X.shape
        
        # 1. 正向化处理（所有指标转为正向）
        X_pos = X.copy()
        for j in range(n):
            if self.all_features[j] in self.cost_features:
                X_pos[:, j] = X_pos[:, j].max() - X_pos[:, j]
        
        # 2. 归一化
        X_norm = np.zeros_like(X_pos)
        for j in range(n):
            min_val = X_pos[:, j].min()
            max_val = X_pos[:, j].max()
            if max_val > min_val:
                X_norm[:, j] = (X_pos[:, j] - min_val) / (max_val - min_val + 1e-10)
            else:
                X_norm[:, j] = 0.5
        
        # 3. 计算比重 p_ij
        p = np.zeros_like(X_norm)
        for j in range(n):
            sum_col = X_norm[:, j].sum()
            if sum_col > 0:
                p[:, j] = X_norm[:, j] / sum_col
        
        # 4. 计算信息熵
        k = 1 / np.log(m)
        E = np.zeros(n)
        for j in range(n):
            p_j = np.where(p[:, j] > 0, p[:, j], 1e-10)
            E[j] = -k * np.sum(p_j * np.log(p_j))
        
        # 5. 计算权重
        d = 1 - E
        weights = d / d.sum()
        
        return weights, X_norm
    
    def _transform_features(self, attrs):
        """
        特征变换：将原始值转换为算法使用的值
        对数平抑仅在此处进行，不修改原始图数据
        """
        features = []
        for feat in self.all_features:
            val = attrs.get(feat, 0)
            
            # 对数平抑金额类特征（消除长尾分布）
            if feat in ['total_spent', 'purchase_frequency', 'risk_adjusted_spend']:
                val = np.log1p(max(val, 0))
            # 风险特征保持原值（已在 [0,1] 区间）
            elif feat in ['avg_risk', 'avg_shipping_days']:
                val = max(val, 1e-6)
            
            features.append(val)
        return features
    
    def evaluate(self, graph):
        """
        评估图中所有 CoreEnterprise 节点的重要性
        注意：不修改原始图数据，仅读取原始值进行内部变换
        
        Args:
            graph: NetworkX 图对象（包含原始真实值）
            
        Returns:
            dict: {node_id: score} 得分字典
        """
        print("\n[特征提取] 提取 CoreEnterprise 节点特征...")
        
        # 存储特征
        node_ids = []
        feature_matrix = []
        
        for node_id, attrs in graph.nodes(data=True):
            if attrs.get('node_type') != 'CoreEnterprise':
                continue
            
            # 特征变换（对数平抑在此进行）
            features = self._transform_features(attrs)
            
            # 检查是否有有效特征
            if any(f > 0 for f in features):
                node_ids.append(node_id)
                feature_matrix.append(features)
        
        if not node_ids:
            print("    错误：未找到任何 CoreEnterprise 节点")
            return {}
        
        feature_matrix = np.array(feature_matrix)
        print(f"    提取节点数: {len(node_ids)}")
        print(f"    特征矩阵形状: {feature_matrix.shape}")
        
        # 熵权法计算权重
        weights, X_norm = self._entropy_weight(feature_matrix)
        self.weights = weights  # 保存为类属性
        
        print("\n[权重分析] 指标权重计算结果:")
        print("-" * 50)
        for i, feat in enumerate(self.all_features):
            direction = "正向" if feat in self.benefit_features else "负向"
            print(f"  {feat}: {weights[i]:.4f} ({weights[i]*100:.2f}%) [{direction}]")
        print("-" * 50)
        
        # TOPSIS 计算
        # 1. 加权规范化矩阵
        weighted_X = X_norm * weights
        
        # 2. 正负理想解
        Z_pos = weighted_X.max(axis=0)
        Z_neg = weighted_X.min(axis=0)
        
        # 3. 距离计算
        D_pos = np.sqrt(((weighted_X - Z_pos) ** 2).sum(axis=1))
        D_neg = np.sqrt(((weighted_X - Z_neg) ** 2).sum(axis=1))
        
        # 4. 相对接近度（系统重要性得分）
        scores = D_neg / (D_pos + D_neg + 1e-10)
        
        # 返回结果
        return {node_ids[i]: scores[i] for i in range(len(node_ids))}


# ==========================================
# 辅助：节点详细信息获取（读取原始真实值）
# ==========================================
def get_node_details(graph, node_id):
    """
    获取节点的详细信息
    注意：图数据中存储的是原始真实值，直接读取即可
    """
    attrs = graph.nodes[node_id]
    details = {}
    
    # 核心指标 - 原始真实值
    details['total_spent'] = attrs.get('total_spent', 0)
    details['purchase_frequency'] = attrs.get('purchase_frequency', 0)
    details['risk_adjusted_spend'] = attrs.get('risk_adjusted_spend', 0)
    
    # 风险指标 - 直接使用
    details['avg_risk'] = attrs.get('avg_risk', 0.5)
    details['avg_shipping_days'] = attrs.get('avg_shipping_days', 0)
    details['avg_order_value'] = attrs.get('avg_order_value', 0)
    
    return details


# ==========================================
# 主执行流程
# ==========================================
if __name__ == "__main__":
    print("=" * 70)
    print("Entropy-TOPSIS 核心企业系统重要性评估")
    print("=" * 70)
    
    # 文件路径配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(script_dir, "supply_chain_pipeline_output.pkl")
    output_dir = script_dir
    
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_dir}")
    print("-" * 70)
    
    # 1. 加载预处理数据
    if not os.path.exists(input_file):
        print(f"\n错误: 输入文件不存在: {input_file}")
        print("请先运行 data_pipeline.py 生成数据文件")
        exit(1)
    
    try:
        with open(input_file, 'rb') as f:
            data = pickle.load(f)
        fine_graphs = data['fine_graphs']
        print(f"[加载] 成功加载 {len(fine_graphs)} 个时序图")
    except Exception as e:
        print(f"\n错误: {e}")
        exit(1)
    
    # 2. 定义指标（避免多重共线性）
    # 正向指标（越大越好）
    benefit_features = [
        'total_spent',           # 交易规模
        'purchase_frequency',    # 业务粘性（贸易伙伴数）
        'risk_adjusted_spend'    # 风险调整后收益
    ]
    
    # 负向指标（越小越好）
    cost_features = [
        'avg_risk',              # 核心风控指标（违约概率）
        'avg_shipping_days'      # 运营迟滞成本
    ]
    
    print(f"\n[指标定义]")
    print(f"  正向指标: {benefit_features}")
    print(f"  负向指标: {cost_features}")
    
    # 3. 取出第一周数据（不修改原始图属性）
    G_week1 = fine_graphs[0]
    print(f"\n[数据确认] 第一周图包含 {G_week1.number_of_nodes()} 个节点，{G_week1.number_of_edges()} 条边")
    
    # 4. 执行 Entropy-TOPSIS 评估（算法内部自动进行对数平抑）
    topsis = EntropyTOPSIS(benefit_features, cost_features)
    scores = topsis.evaluate(G_week1)
    
    if not scores:
        print("\n错误: 未找到任何有效节点")
        exit(1)
    
    # 5. 排序结果
    sorted_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    # 6. 输出 Top 20（系统重要性节点）
    print("\n" + "=" * 90)
    print(" Week 1 【系统性重要节点】Top 20")
    print("=" * 90)
    print("定义：这些企业掌握着巨大的资金流，对网络连通性至关重要。")
    print("      它们可能暗藏较高风险，是供应链金融的重点监管对象。")
    print("-" * 90)
    print(f"{'排名':<6} {'节点ID':<12} {'系统重要性分':<12} {'真实交易额':<15} {'违约风险':<12} {'贸易伙伴数':<10}")
    print("-" * 90)
    
    for i, (node_id, score) in enumerate(sorted_nodes[:20]):
        details = get_node_details(G_week1, node_id)
        real_spent = details['total_spent']
        risk_pct = details['avg_risk'] * 100
        partner_count = details['purchase_frequency']
        
        node_str = str(node_id)[:12]
        print(f"{i+1:<6} {node_str:<12} {score:.4f}       "
              f"${real_spent:>12,.0f}   {risk_pct:>5.1f}%        {partner_count:>8.0f}")
    
    # 7. 输出 Bottom 10（高危边缘节点）
    print("\n" + "=" * 90)
    print(" Week 1 【高危边缘节点】Bottom 10")
    print("=" * 90)
    print("这些企业资金体量极小且伴随高违约风险")
    print("-" * 90)
    print(f"{'排名':<6} {'节点ID':<12} {'系统重要性分':<12} {'真实交易额':<15} {'违约风险':<12} {'贸易伙伴数':<10}")
    print("-" * 90)
    
    for i, (node_id, score) in enumerate(sorted_nodes[-10:]):
        details = get_node_details(G_week1, node_id)
        real_spent = details['total_spent']
        risk_pct = details['avg_risk'] * 100
        partner_count = details['purchase_frequency']
        rank = len(sorted_nodes) - 10 + i + 1
        
        node_str = str(node_id)[:12]
        print(f"{rank:<6} {node_str:<12} {score:.4f}       "
              f"${real_spent:>12,.0f}   {risk_pct:>5.1f}%        {partner_count:>8.0f}")
    
    # 8. 统计信息
    scores_array = np.array(list(scores.values()))
    print("\n" + "=" * 70)
    print("得分统计信息:")
    print("-" * 70)
    print(f"  最高得分: {scores_array.max():.4f}")
    print(f"  最低得分: {scores_array.min():.4f}")
    print(f"  平均得分: {scores_array.mean():.4f}")
    print(f"  标准差: {scores_array.std():.4f}")
    
    percentiles = [10, 25, 50, 75, 90]
    print(f"\n得分分位数:")
    for p in percentiles:
        print(f"  {p}%: {np.percentile(scores_array, p):.4f}")
    
    # 9. 高风险高重要性节点分析（关键发现）
    print("\n" + "=" * 70)
    print("【关键发现】高风险高重要性节点分析")
    print("=" * 70)
    print("以下节点同时具有高系统重要性（>0.3）和高违约风险（>30%）：")
    print("这些企业是'大而不倒'的典型代表，需要重点监控和优先保护。")
    print("-" * 70)
    
    high_risk_high_importance = []
    for node_id, score in sorted_nodes:
        if score > 0.3:
            details = get_node_details(G_week1, node_id)
            if details['avg_risk'] > 0.3:
                high_risk_high_importance.append((node_id, score, details))
    
    if high_risk_high_importance:
        for node_id, score, details in high_risk_high_importance[:10]:
            real_spent = details['total_spent']
            partner_count = details['purchase_frequency']
            print(f"  节点 {node_id}: 得分={score:.4f}, 风险={details['avg_risk']:.1%}, "
                  f"交易额=${real_spent:,.0f}, 贸易伙伴数={partner_count:.0f}")
        print(f"\n共发现 {len(high_risk_high_importance)} 个高风险高重要性节点")
    else:
        print("  未发现高风险高重要性节点（风险指标权重已生效，高风险企业被有效降权）")
    
    # 10. 保存结果
    output_file = os.path.join(output_dir, "entropy_topsis_results.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump({
            'scores': scores,
            'sorted_nodes': sorted_nodes,
            'weights': topsis.weights,
            'feature_names': topsis.all_features,
            'benefit_features': benefit_features,
            'cost_features': cost_features
        }, f)
    
    print(f"\n完整结果已保存至: {output_file}")
    
    print("\n" + "=" * 70)
    print("评估完成！下一步可进行:")
    print("  1. ISA-TS 资金流优化分配（优先保护高重要性节点）")
    print("  2. 蒙特卡洛压力测试（按重要性排序模拟节点失效）")
    print("=" * 70)