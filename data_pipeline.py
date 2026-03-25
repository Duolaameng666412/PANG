import pandas as pd
import networkx as nx
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import community.community_louvain as community_louvain
except ImportError:
    print("请安装 python-louvain: pip install python-louvain")
    community_louvain = None


# ==========================================
# 辅助函数：安全编码器转换（动态扩展）
# ==========================================
class SafeLabelEncoder:
    """支持动态扩展的标签编码器，解决时间窗口中新节点出现的问题"""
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
                # 动态扩展编码器
                new_idx = len(self.classes_)
                self.classes_ = np.append(self.classes_, label)
                self.class_to_idx[label] = new_idx
                result.append(new_idx)
        return np.array(result)
    
    def fit_transform(self, labels):
        self.fit(labels)
        return self.transform(labels)


# ==========================================
# 步骤一：数据源加载与基础清洗
# ==========================================
def step1_load_and_clean_data(file_path):
    print("[步骤一] 加载与清洗数据...")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    df = pd.read_csv(file_path, encoding='latin1')
    print(f"    原始数据行数: {len(df):,}")
    print(f"    原始字段数: {len(df.columns)}")
    
    # 确定客户标识字段
    if 'Order Customer Id' in df.columns:
        df['Order Customer Name'] = df['Order Customer Id'].astype(str)
        print(f"    使用 'Order Customer Id' 作为客户标识")
    elif 'Customer Id' in df.columns:
        df['Order Customer Name'] = df['Customer Id'].astype(str)
        print(f"    使用 'Customer Id' 作为客户标识")
    else:
        df['Order Customer Name'] = 'CUST_' + df.index.astype(str)
        print(f"    警告: 未找到客户ID字段，生成虚拟ID")
    
    # 确定订单状态字段
    if 'Order Status' in df.columns:
        valid_status = ['COMPLETE', 'CLOSED']
        df = df[df['Order Status'].isin(valid_status)]
        print(f"    有效订单数: {len(df):,}")
    else:
        print("    警告: 未找到 Order Status 字段，保留所有订单")
    
    # 时间转换
    if 'order date (DateOrders)' in df.columns:
        df['order_date'] = pd.to_datetime(df['order date (DateOrders)'], errors='coerce')
        df = df.dropna(subset=['order_date'])
        print(f"    时间范围: {df['order_date'].min()} 至 {df['order_date'].max()}")
    
    # 检查 Late_delivery_risk 的分布
    if 'Late_delivery_risk' in df.columns:
        risk_vals = df['Late_delivery_risk'].dropna()
        if len(risk_vals) > 0:
            print(f"    Late_delivery_risk 范围: [{risk_vals.min():.3f}, {risk_vals.max():.3f}], 均值: {risk_vals.mean():.3f}")
    
    return df


# ==========================================
# 步骤二：联合键重构与全局编码
# ==========================================
def step2_build_global_encoder(df):
    print("[步骤二] 构建联合键与全局节点编码器...")
    
    # 处理可能的空值
    df['Department Name'] = df['Department Name'].fillna('Unknown')
    df['Category Name'] = df['Category Name'].fillna('Unknown')
    df['Order Region'] = df['Order Region'].fillna('Unknown')
    
    df['asset_node'] = (
        df['Department Name'].astype(str) + "_" +
        df['Category Name'].astype(str) + "_" +
        df['Order Region'].astype(str)
    )
    
    # 统计各类型节点数量
    core_count = df['Order Customer Name'].nunique()
    hub_count = df['Order Region'].nunique()
    asset_count = df['asset_node'].nunique()
    print(f"    原始节点统计: 核心企业={core_count}, 分销枢纽={hub_count}, 资产节点={asset_count}")
    
    all_nodes = pd.concat([
        df['Order Customer Name'].astype(str) + '_CORE',
        df['Order Region'].astype(str) + '_DIST',
        df['asset_node'].astype(str) + '_ASSET'
    ]).unique()
    
    # 使用安全编码器
    encoder = SafeLabelEncoder()
    encoder.fit(all_nodes)
    print(f"    全局节点编码完成，总节点数: {len(encoder.classes_)}")
    return df, encoder


# ==========================================
# 步骤七：全局特征标准化器
# ==========================================
class FeatureNormalizer:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.feature_names = []
        self.feature_stats = {}
    
    def fit_transform(self, graphs):
        print("[步骤七] 执行全局特征标准化...")
        all_features = []
        
        for G in graphs:
            for _, attrs in G.nodes(data=True):
                # 修正：支持 numpy 数值类型
                numeric_attrs = {}
                for k, v in attrs.items():
                    if k == 'node_type':
                        continue
                    if isinstance(v, (int, float, np.integer, np.floating)):
                        numeric_attrs[k] = float(v)
                
                if numeric_attrs:
                    all_features.append(numeric_attrs)
        
        if not all_features:
            print("    警告：未找到数值特征，跳过标准化")
            return graphs
        
        all_feature_names = set()
        for attrs in all_features:
            all_feature_names.update(attrs.keys())
        self.feature_names = sorted(all_feature_names)
        
        X = np.array([[attrs.get(name, 0) for name in self.feature_names] 
                      for attrs in all_features])
        
        self.scaler.fit(X)
        self.feature_stats = {
            'min': X.min(axis=0),
            'max': X.max(axis=0),
            'mean': X.mean(axis=0),
            'std': X.std(axis=0)
        }
        
        print(f"    特征数量: {len(self.feature_names)}")
        print(f"    特征名称: {self.feature_names[:10]}{'...' if len(self.feature_names) > 10 else ''}")
        
        for G in graphs:
            for _, attrs in G.nodes(data=True):
                vec = [attrs.get(name, 0) for name in self.feature_names]
                vec_norm = self.scaler.transform([vec])[0]
                for i, name in enumerate(self.feature_names):
                    attrs[f'{name}_norm'] = float(vec_norm[i])
        
        return graphs


# ==========================================
# 核心构建器：步骤三至六
# ==========================================
class FinancialGraphBuilder:
    def __init__(self, encoder, lgd=0.6, carryover_rate=0.3, capital_cost_rate=0.05):
        self.encoder = encoder
        self.lgd = lgd
        self.carryover_rate = carryover_rate
        self.capital_cost_rate = capital_cost_rate / 365
        self.debug_counter = 0
    
    def _safe_std(self, series):
        if isinstance(series, pd.Series):
            if len(series) > 1:
                std_val = series.std()
            else:
                std_val = 0.05
        else:
            std_val = 0.05
        return 0.05 if pd.isna(std_val) or std_val == 0 else std_val
    
    def _safe_transform(self, label):
        """安全地将标签转换为编码ID（动态扩展）"""
        return self.encoder.transform([label])[0]
    
    # ==========================================
    # 步骤四：金融语义细粒度图构建
    # ==========================================
    def build_fine_graph(self, group, carryover_flows, period):
        G = nx.DiGraph(period=period)
        
        if group.empty:
            return G
        
        # ---------- 添加节点 ----------
        # 核心企业节点
        if 'Order Customer Name' in group.columns and 'Order Item Total' in group.columns:
            core_stats = group.groupby('Order Customer Name').agg({
                'Order Item Total': ['sum', 'mean', 'count'],
                'Late_delivery_risk': 'mean'
            }).reset_index()
            
            for _, row in core_stats.iterrows():
                try:
                    node_id = self._safe_transform(str(row['Order Customer Name']) + '_CORE')
                    total_spent = row[('Order Item Total', 'sum')] if ('Order Item Total', 'sum') in row.index else 0
                    avg_risk = row[('Late_delivery_risk', 'mean')] if ('Late_delivery_risk', 'mean') in row.index else 0.5
                    avg_order_value = row[('Order Item Total', 'mean')] if ('Order Item Total', 'mean') in row.index else 0
                    purchase_frequency = row[('Order Item Total', 'count')] if ('Order Item Total', 'count') in row.index else 0
                    
                    G.add_node(node_id, node_type='CoreEnterprise',
                               total_spent=float(total_spent),
                               avg_order_value=float(avg_order_value),
                               purchase_frequency=float(purchase_frequency),
                               avg_risk=float(avg_risk),
                               risk_adjusted_spend=float(total_spent * (1 - avg_risk)))
                except Exception as e:
                    continue
        
        # 分销枢纽节点
        if 'Order Region' in group.columns and 'Order Item Total' in group.columns:
            hub_stats = group.groupby('Order Region').agg({
                'Order Item Total': 'sum',
                'Late_delivery_risk': 'mean'
            }).reset_index()
            
            for _, row in hub_stats.iterrows():
                try:
                    node_id = self._safe_transform(str(row['Order Region']) + '_DIST')
                    throughput = row['Order Item Total'] if 'Order Item Total' in row.index else 0
                    hub_risk = row['Late_delivery_risk'] if 'Late_delivery_risk' in row.index else 0.5
                    
                    G.add_node(node_id, node_type='DistributionHub',
                               throughput=float(throughput),
                               hub_risk=float(hub_risk))
                except Exception as e:
                    continue
        
        # 资产节点（联合键已打散）
        if 'asset_node' in group.columns and 'Order Item Total' in group.columns:
            asset_stats = group.groupby('asset_node').agg({
                'Order Item Total': 'sum'
            }).reset_index()
            
            for _, row in asset_stats.iterrows():
                try:
                    node_id = self._safe_transform(str(row['asset_node']) + '_ASSET')
                    total_value = row['Order Item Total'] if 'Order Item Total' in row.index else 0
                    
                    G.add_node(node_id, node_type='Asset',
                               total_value=float(total_value))
                except Exception as e:
                    continue
        
        # ---------- 添加边 ----------
        # 边类型1: Core → Hub (支付流)
        if 'Order Customer Name' in group.columns and 'Order Region' in group.columns and 'Order Item Total' in group.columns:
            core_to_hub = group.groupby(['Order Customer Name', 'Order Region']).agg({
                'Order Item Total': 'sum',
                'Late_delivery_risk': ['mean', 'std']
            }).reset_index()
            
            for _, row in core_to_hub.iterrows():
                try:
                    u = self._safe_transform(str(row['Order Customer Name']) + '_CORE')
                    v = self._safe_transform(str(row['Order Region']) + '_DIST')
                    
                    base_flow = row[('Order Item Total', 'sum')] if ('Order Item Total', 'sum') in row.index else 0
                    risk_mean = row[('Late_delivery_risk', 'mean')] if ('Late_delivery_risk', 'mean') in row.index else 0.5
                    risk_std = self._safe_std(row[('Late_delivery_risk', 'std')]) if ('Late_delivery_risk', 'std') in row.index else 0.05
                    carryover = carryover_flows.get((u, v), 0)
                    actual_flow = base_flow + carryover
                    
                    weight = (30 * self.capital_cost_rate) + (risk_mean * self.lgd)
                    capacity = actual_flow * (1 - risk_mean) if risk_mean < 1 else actual_flow * 0.01
                    
                    G.add_edge(u, v, edge_type='payment_flow',
                               base_flow=float(base_flow), 
                               carryover=float(carryover), 
                               actual_flow=float(actual_flow),
                               risk_mean=float(risk_mean), 
                               risk_std=float(risk_std),
                               weight=float(weight), 
                               capacity=float(capacity), 
                               is_virtual=False)
                except Exception as e:
                    continue
        
        # 边类型2: Core → Asset (贸易信用)
        if 'Order Customer Name' in group.columns and 'asset_node' in group.columns:
            core_to_asset = group.groupby(['Order Customer Name', 'asset_node']).agg({
                'Order Item Total': 'sum',
                'Late_delivery_risk': ['mean', 'std']
            }).reset_index()
            
            for _, row in core_to_asset.iterrows():
                try:
                    u = self._safe_transform(str(row['Order Customer Name']) + '_CORE')
                    v = self._safe_transform(str(row['asset_node']) + '_ASSET')
                    
                    base_flow = row[('Order Item Total', 'sum')] if ('Order Item Total', 'sum') in row.index else 0
                    risk_mean = row[('Late_delivery_risk', 'mean')] if ('Late_delivery_risk', 'mean') in row.index else 0.5
                    risk_std = self._safe_std(row[('Late_delivery_risk', 'std')]) if ('Late_delivery_risk', 'std') in row.index else 0.05
                    carryover = carryover_flows.get((u, v), 0)
                    actual_flow = base_flow + carryover
                    
                    weight = risk_mean * self.lgd
                    capacity = base_flow * (1 - risk_mean) if risk_mean < 1 else base_flow * 0.01
                    
                    G.add_edge(u, v, edge_type='trade_credit',
                               base_flow=float(base_flow), 
                               carryover=float(carryover), 
                               actual_flow=float(actual_flow),
                               risk_mean=float(risk_mean), 
                               risk_std=float(risk_std),
                               weight=float(weight), 
                               capacity=float(capacity), 
                               is_virtual=False)
                except Exception as e:
                    continue
        
        # 边类型3: Hub → Asset (存货质押)
        if 'Order Region' in group.columns and 'asset_node' in group.columns:
            hub_to_asset = group.groupby(['Order Region', 'asset_node']).agg({
                'Order Item Total': 'sum'
            }).reset_index()
            
            for _, row in hub_to_asset.iterrows():
                try:
                    u = self._safe_transform(str(row['Order Region']) + '_DIST')
                    v = self._safe_transform(str(row['asset_node']) + '_ASSET')
                    
                    base_flow = row['Order Item Total'] if 'Order Item Total' in row.index else 0
                    pledge_rate = 0.5
                    capacity = base_flow * pledge_rate
                    weight = 0.03
                    
                    G.add_edge(u, v, edge_type='inventory_pledge',
                               base_flow=float(base_flow), 
                               actual_flow=float(base_flow),
                               risk_mean=0.0, 
                               risk_std=0.0,
                               weight=float(weight), 
                               capacity=float(capacity), 
                               is_virtual=False)
                except Exception as e:
                    continue
        
        # 调试：每20周输出一次风险分布
        self.debug_counter += 1
        if self.debug_counter % 20 == 0 and G.number_of_edges() > 0:
            risk_vals = [data.get('risk_mean', 0) for _, _, data in G.edges(data=True)]
            if risk_vals:
                print(f"    调试: 周 {period}, 边数={G.number_of_edges()}, "
                      f"risk_mean 范围=[{min(risk_vals):.3f}, {max(risk_vals):.3f}], "
                      f"均值={np.mean(risk_vals):.3f}")
        
        return G
    
    # ==========================================
    # 步骤五：虚拟债务注入与状态结转
    # ==========================================
    def inject_virtual_debt_and_update(self, G, carryover_flows):
        # 注入虚拟债务边
        virtual_count = 0
        for (u, v), debt in carryover_flows.items():
            if debt > 1e-6 and not G.has_edge(u, v):
                G.add_edge(u, v, edge_type='carried_debt',
                           base_flow=0, carryover=debt, actual_flow=debt,
                           risk_mean=0.99, risk_std=0.01,
                           weight=debt * self.capital_cost_rate * 365,
                           capacity=0, is_virtual=True)
                virtual_count += 1
        
        # 计算下期结转
        new_carryover = {}
        for u, v, data in G.edges(data=True):
            actual = data.get('actual_flow', data.get('base_flow', 0))
            risk = data.get('risk_mean', 0)
            unsettled = actual * risk * self.lgd * self.carryover_rate
            if unsettled > 1e-6:
                new_carryover[(u, v)] = unsettled
        
        return G, new_carryover
    
    # ==========================================
    # 步骤六：Louvain社区检测 + 超图聚合
    # ==========================================
    def build_super_graph(self, G_fine):
        if community_louvain is None:
            return nx.DiGraph()
        
        try:
            if G_fine.number_of_nodes() < 2:
                return nx.DiGraph()
            
            G_undirected = G_fine.to_undirected()
            partition = community_louvain.best_partition(G_undirected)
            
            G_coarse = nx.DiGraph()
            for comm_id, nodes in partition.items():
                internal_flow = sum(
                    G_fine[u][v].get('actual_flow', 0)
                    for u, v in G_fine.edges()
                    if partition.get(u) == comm_id and partition.get(v) == comm_id
                )
                G_coarse.add_node(comm_id, node_count=len(nodes), internal_flow=float(internal_flow))
            
            for u, v, data in G_fine.edges(data=True):
                cu, cv = partition.get(u), partition.get(v)
                if cu != cv and cu is not None and cv is not None:
                    flow = data.get('actual_flow', 0)
                    if G_coarse.has_edge(cu, cv):
                        G_coarse[cu][cv]['total_flow'] = G_coarse[cu][cv].get('total_flow', 0) + flow
                    else:
                        G_coarse.add_edge(cu, cv, total_flow=float(flow))
            
            return G_coarse
        except Exception as e:
            return nx.DiGraph()


# ==========================================
# 步骤八：初始容量超载侦测（修正版：捕获虚拟债务）
# ==========================================
def step8_compute_overcapacity(G):
    """
    计算容量超载统计
    关键修正：捕获容量=0的虚拟债务边（这是最严重的超载）
    """
    violations = 0
    overcap_ratios = []
    by_edge_type = {}
    
    for u, v, data in G.edges(data=True):
        actual = data.get('actual_flow', data.get('base_flow', 0))
        capacity = data.get('capacity', 0)
        edge_type = data.get('edge_type', 'unknown')
        
        # 修正：只要实际资金大于容量，就是超载
        # 包括容量=0的虚拟债务边（信用额度耗尽）
        if actual > capacity:
            violations += 1
            # 引入 epsilon 防止分母为0
            safe_capacity = max(capacity, 1e-9)
            ratio = (actual - capacity) / safe_capacity
            
            # 对于虚拟债务，超载率可能无穷大，设定合理上限（1000%）
            ratio = min(ratio, 10.0)
            
            overcap_ratios.append(ratio)
            
            if edge_type not in by_edge_type:
                by_edge_type[edge_type] = []
            by_edge_type[edge_type].append(ratio)
    
    # 按边类型统计
    by_type_summary = {}
    for etype, ratios in by_edge_type.items():
        by_type_summary[etype] = {
            'count': len(ratios),
            'avg_ratio': np.mean(ratios) if ratios else 0,
            'max_ratio': max(ratios) if ratios else 0
        }
    
    return {
        'violation_rate': violations / max(G.number_of_edges(), 1),
        'avg_overcap': np.mean(overcap_ratios) if overcap_ratios else 0,
        'max_overcap': max(overcap_ratios) if overcap_ratios else 0,
        'violation_count': violations,
        'by_edge_type': by_type_summary
    }


# ==========================================
# 辅助：风险分布详细分析
# ==========================================
def analyze_risk_distribution(graphs):
    """分析风险值的分布"""
    all_risks = []
    for G in graphs[:10]:
        for _, _, data in G.edges(data=True):
            risk = data.get('risk_mean', None)
            if risk is not None:
                all_risks.append(risk)
    
    if all_risks:
        print(f"\n[风险分析] 共收集 {len(all_risks)} 个风险值")
        print(f"    最小值: {min(all_risks):.4f}")
        print(f"    最大值: {max(all_risks):.4f}")
        print(f"    均值: {np.mean(all_risks):.4f}")
        print(f"    标准差: {np.std(all_risks):.4f}")
        unique_vals = set(round(r, 2) for r in all_risks)
        print(f"    唯一值数量: {len(unique_vals)}")
        if len(unique_vals) <= 3:
            print(f"    警告: 风险值过于单一，可能导致超载率计算异常")
    return all_risks


# ==========================================
# 分片保存函数
# ==========================================
def save_weekly_graphs(fine_graphs, output_dir):
    """将每周图单独保存为独立文件（分片存储）"""
    print("\n[分片保存] 正在保存每周图数据...")
    os.makedirs(output_dir, exist_ok=True)
    
    for i, G in enumerate(fine_graphs):
        week_file = os.path.join(output_dir, f"graph_week_{i:03d}.pkl")
        with open(week_file, 'wb') as f:
            pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        if (i + 1) % 20 == 0:
            print(f"    已保存 {i+1}/{len(fine_graphs)} 周...")
    
    print(f"分片保存完成！共 {len(fine_graphs)} 个文件，保存在 {output_dir}/")


# ==========================================
# 主执行管道
# ==========================================
if __name__ == "__main__":
    print("=" * 70)
    print("供应链金融时序图构建 Pipeline (v2.0 - 支持分片存储)")
    print("=" * 70)
    
    # 文件路径配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(script_dir, "data_archive", "DataCoSupplyChainDataset.csv")
    output_file = os.path.join(script_dir, "supply_chain_pipeline_output.pkl")
    weekly_dir = os.path.join(script_dir, "weekly_graphs")  # 分片存储目录
    
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print(f"分片目录: {weekly_dir}")
    print("-" * 70)
    
    # 步骤一 & 二
    try:
        df = step1_load_and_clean_data(input_file)
        df, encoder = step2_build_global_encoder(df)
    except FileNotFoundError as e:
        print(f"\n错误: {e}")
        print("\n请检查以下事项:")
        print("1. 确认 data_archive 文件夹与 data_pipeline.py 在同一目录下")
        print("2. 确认文件名正确: DataCoSupplyChainDataset.csv")
        exit(1)
    except Exception as e:
        print(f"\n错误: {e}")
        exit(1)
    
    # 初始化构建器
    builder = FinancialGraphBuilder(encoder)
    fine_graphs, coarse_graphs = [], []
    carryover_flows = {}
    
    # 步骤三：时序切片
    print("\n[步骤三] 时序切片与图网络演化构建...")
    df.set_index('order_date', inplace=True)
    
    start_date = df.index.min()
    end_date = df.index.max()
    print(f"    时间范围: {start_date.date()} 至 {end_date.date()}")
    
    week_count = 0
    total_weeks = len(df.groupby(pd.Grouper(freq='W')))
    print(f"    预计处理 {total_weeks} 周...")
    
    for period, group in df.groupby(pd.Grouper(freq='W')):
        if group.empty:
            continue
        
        G_fine = builder.build_fine_graph(group, carryover_flows, period)
        G_fine, carryover_flows = builder.inject_virtual_debt_and_update(G_fine, carryover_flows)
        G_coarse = builder.build_super_graph(G_fine)
        
        fine_graphs.append(G_fine)
        coarse_graphs.append(G_coarse)
        week_count += 1
        
        if week_count % 10 == 0 or week_count == total_weeks:
            print(f"    已处理 {week_count}/{total_weeks} 周...")
    
    print(f"\n    共构建 {len(fine_graphs)} 个时序图")
    
    if len(fine_graphs) == 0:
        print("\n错误: 未构建任何时序图，请检查数据")
        exit(1)
    
    print(f"    首个时间窗口: {fine_graphs[0].graph.get('period', 'N/A')}")
    print(f"    末个时间窗口: {fine_graphs[-1].graph.get('period', 'N/A')}")
    
    avg_nodes = np.mean([G.number_of_nodes() for G in fine_graphs])
    avg_edges = np.mean([G.number_of_edges() for G in fine_graphs])
    print(f"    平均节点数: {avg_nodes:.0f}, 平均边数: {avg_edges:.0f}")
    
    # 风险分布分析
    analyze_risk_distribution(fine_graphs)
    
    # 步骤七：特征标准化
    print("\n[步骤七] 全局特征标准化...")
    normalizer = FeatureNormalizer()
    fine_graphs = normalizer.fit_transform(fine_graphs)
    
    # 步骤八：超载侦测（使用修正后的函数）
    print("\n[步骤八] 初始容量超载侦测分析：")
    violation_summary = []
    print("-" * 85)
    print(f"{'Week':<6} {'边数':<8} {'边类型分布':<35} {'超载率':<12} {'平均超载':<12}")
    print("-" * 85)
    
    for i, G in enumerate(fine_graphs[:min(20, len(fine_graphs))]):
        metrics = step8_compute_overcapacity(G)
        violation_summary.append(metrics)
        
        # 统计边类型
        edge_types = {}
        for _, _, data in G.edges(data=True):
            et = data.get('edge_type', 'unknown')
            edge_types[et] = edge_types.get(et, 0) + 1
        type_str = ', '.join([f"{k}:{v}" for k, v in list(edge_types.items())[:3]])
        if len(edge_types) > 3:
            type_str += f" +{len(edge_types)-3}"
        
        print(f"{i+1:<6} {G.number_of_edges():<8} {type_str:<35} "
              f"{metrics['violation_rate']:.1%}      {metrics['avg_overcap']:<12.2f}")
    
    if len(fine_graphs) > 20:
        print(f"... 共 {len(fine_graphs)} 周，仅显示前20周")
    print("-" * 85)
    
    # 计算整体统计
    if violation_summary:
        avg_violation = np.mean([v['violation_rate'] for v in violation_summary])
        avg_overcap = np.mean([v['avg_overcap'] for v in violation_summary])
        print(f"\n整体统计 (前{min(20, len(fine_graphs))}周):")
        print(f"    平均超载率: {avg_violation:.1%}")
        print(f"    平均超额倍数: {avg_overcap:.2f}")
        
        # 论文话术提示
        if avg_violation > 0.95:
            print("\n" + "=" * 70)
            print("📊 【论文写作提示】")
            print("=" * 70)
            print("初始网络处于严重超载状态:")
            print(f"  - {avg_violation:.1%} 的贸易链路违反信用额度约束")
            print(f"  - 平均超额倍数 {avg_overcap:.2f}（即实际资金流超出信用额度{avg_overcap*100:.0f}%）")
            print("")
            print("这为引入 ISA-TS 算法提供了绝对正当性:")
            print("  '若不进行干预，累积的贸易信用违约将引发级联式破产...'")
            print("=" * 70)
    
    # 按边类型分析超载
    print(f"\n按边类型超载分析 (第1周):")
    if len(fine_graphs) > 0:
        first_week_metrics = step8_compute_overcapacity(fine_graphs[0])
        for etype, stats in first_week_metrics['by_edge_type'].items():
            print(f"    {etype}: 超载边数={stats['count']}, 平均超载={stats['avg_ratio']:.2f}")
    
    # ==========================================
    # 保存结果（两种格式）
    # ==========================================
    
    # 1. 保存完整的大文件（向后兼容）
    print("\n[保存] 正在保存完整结果文件...")
    with open(output_file, 'wb') as f:
        pickle.dump({
            'fine_graphs': fine_graphs,
            'coarse_graphs': coarse_graphs,
            'encoder': encoder,
            'normalizer': normalizer,
            'violation_summary': violation_summary,
            'total_weeks': len(fine_graphs),
            'avg_nodes': avg_nodes,
            'avg_edges': avg_edges
        }, f)
    print(f"完整文件已保存至: {output_file} ({os.path.getsize(output_file)/1024/1024:.1f} MB)")
    
    # 2. 分片保存每周图（按需加载专用）
    save_weekly_graphs(fine_graphs, weekly_dir)
    
    # 3. 保存元数据（轻量级，供后续分析使用）
    meta_data = {
        'encoder': encoder,
        'normalizer': normalizer,
        'total_weeks': len(fine_graphs),
        'avg_nodes': avg_nodes,
        'avg_edges': avg_edges,
        'violation_summary': violation_summary
    }
    meta_file = os.path.join(script_dir, "pipeline_meta.pkl")
    with open(meta_file, 'wb') as f:
        pickle.dump(meta_data, f)
    print(f"元数据已保存至: {meta_file}")
    
    print(f"\n 最终统计:")
    print(f"   总时序图数量: {len(fine_graphs)}")
    print(f"   总超图数量: {len(coarse_graphs)}")
    if violation_summary:
        print(f"   平均超载率: {avg_violation:.1%}")
    
    print("\n" + "=" * 70)
    print(" 预处理完成！")
    print("=" * 70)
    print("\n下一步可进行:")
    print("  1. Entropy-TOPSIS 节点重要性评估")
    print("  2. ISA-TS 资金流优化分配")
    print("  3. 蒙特卡洛压力测试与韧性评分")
    print("  4. 按需加载时序分析（使用 weekly_graphs/ 目录）")
    print("=" * 70)