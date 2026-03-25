import pandas as pd

# 读取数据
df = pd.read_csv('data_archive/DataCoSupplyChainDataset.csv', 
                 encoding='latin1', nrows=5)

# 打印所有列名
print("数据集字段名列表：")
for i, col in enumerate(df.columns):
    print(f"  {i+1}. {col}")