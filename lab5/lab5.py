import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

data = pd.read_csv('Wholesale customers data.csv')

features = [
    'Fresh',
    'Milk',
    'Grocery',
    'Frozen',
    'Detergents_Paper',
    'Delicassen'
]

def plot_cluster_expenses(labels, title):
    # cредние расходы клиентов каждого кластера
    cluster_data = data.copy()
    cluster_data['Cluster'] = labels

    averages = cluster_data.groupby('Cluster')[features].mean()

    # Строим график
    averages.T.plot(kind='bar', figsize=(12, 6))

    plt.xlabel('Категория товаров')
    plt.ylabel('Средние расходы')
    plt.title(title)
    plt.xticks(rotation=30, ha='right')
    plt.legend(title='Кластер')
    plt.grid(axis='y')
    plt.tight_layout()
    plt.show()


scaler = StandardScaler()

data_scaled = data.copy()
data_scaled[features] = scaler.fit_transform(data[features])

# кластеризация

# K-Means (метод K-средних).

X = data_scaled[features]
model = KMeans(n_clusters=3, random_state=73, n_init=5)
labels = model.fit_predict(X)

cluster_counts = pd.Series(labels).value_counts().sort_index()

print("\nКоличество клиентов в каждом кластере K-Means:")
print(cluster_counts)
# график распределения по K-Means
# plt.figure(figsize=(8, 5))
# plt.bar(cluster_counts.index, cluster_counts.values)
# plt.xlabel('Номер кластера')
# plt.ylabel('Количество клиентов')
# plt.title('Распределение клиентов по кластерам (KMeans)')
# plt.xticks(cluster_counts.index)
# plt.grid(axis='y')
# plt.show()

# AgglomerativeClustering иерархическая кластеризация
model_agg = AgglomerativeClustering(
    n_clusters=3,
    linkage='ward'
)

labels_agg = model_agg.fit_predict(X)

print("\nКоличество клиентов в каждом кластере AgglomerativeClustering:")
print(pd.Series(labels_agg).value_counts().sort_index())

# DBSCAN плотные области обьектов

model_dbscan = DBSCAN(
    eps=0.09,
    min_samples=10,
    metric='correlation'
)

labels_dbscan = model_dbscan.fit_predict(X)

print("\nКоличество клиентов в каждом кластере DBSCAN:")
print(pd.Series(labels_dbscan).value_counts().sort_index())


plot_cluster_expenses(labels, 'KMeans: средние расходы по кластерам')

plot_cluster_expenses(labels_agg, 'AgglomerativeClustering: средние расходы по кластерам')

plot_cluster_expenses(labels_dbscan, 'DBSCAN: средние расходы по кластерам')