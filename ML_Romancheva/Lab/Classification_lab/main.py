import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
import seaborn as sns
import matplotlib.patches as mpatches
import time
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from collections import Counter
import warnings
import os
import gdown

warnings.filterwarnings("ignore")

# Создаем папку для выходных данных
os.makedirs('output', exist_ok=True)

print("Загрузка данных...")
# Скачиваем данные если их нет
if not os.path.exists('creditcard.csv'):
    print("Скачивание файла creditcard.csv...")
    url = 'https://drive.google.com/uc?id=1jKkW4AFLLyn3dNeoJOxBkBAPsdeRR8xi'
    gdown.download(url, 'creditcard.csv', quiet=False)

df = pd.read_csv('creditcard.csv')

print("Описательный анализ...")
print(df.describe())
print("Максимальное количество пропущенных значений:", df.isnull().sum().max())
print(df.info())
print("Колонки:", df.columns)

# Расчет процента транзакций
print('Обычные транзакции составляют', 
      round(df['Class'].value_counts()[0]/len(df) * 100,2), '% данных')
print('Мошеннические транзакции составляют', 
      round(df['Class'].value_counts()[1]/len(df) * 100,2), '% данных')

# Визуализация распределения классов
colors = ["#0101DF", "#DF0101"]
plt.figure(figsize=(8, 6))
sns.countplot(x='Class', data=df, palette=colors)
plt.title('Распределение классов \n (0: Не мошенник || 1: Мошенник)', fontsize=14)
plt.savefig('output/class_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Распределение сумм и времени транзакций
fig, ax = plt.subplots(1, 2, figsize=(18,4))

amount_val = df['Amount'].values
time_val = df['Time'].values

sns.histplot(amount_val, ax=ax[0], color='r', bins=50)
ax[0].set_title('Распределение сумм транзакций', fontsize=14)
ax[0].set_xlim([min(amount_val), 5000])

sns.histplot(time_val, ax=ax[1], color='b', bins=50)
ax[1].set_title('Распределение времени транзакций', fontsize=14)
ax[1].set_xlim([min(time_val), max(time_val)])

plt.savefig('output/amount_time_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Масштабирование данных
print("Масштабирование данных...")
rob_scaler = RobustScaler()
df['scaled_amount'] = rob_scaler.fit_transform(df['Amount'].values.reshape(-1,1))
df['scaled_time'] = rob_scaler.fit_transform(df['Time'].values.reshape(-1,1))

df.drop(['Time','Amount'], axis=1, inplace=True)

scaled_amount = df['scaled_amount']
scaled_time = df['scaled_time']

df.drop(['scaled_amount', 'scaled_time'], axis=1, inplace=True)
df.insert(0, 'scaled_amount', scaled_amount)
df.insert(1, 'scaled_time', scaled_time)

print("Данные после масштабирования:")
print(df.head())

# Разбиение на обучающую и тестовую выборки
X = df.drop('Class', axis=1)
y = df['Class']

skf = StratifiedKFold(n_splits=5, random_state=None, shuffle=False)

for train_index, test_index in skf.split(X, y):
    original_Xtrain, original_Xtest = X.iloc[train_index], X.iloc[test_index]
    original_ytrain, original_ytest = y.iloc[train_index], y.iloc[test_index]

original_Xtrain = original_Xtrain.values
original_Xtest = original_Xtest.values
original_ytrain = original_ytrain.values
original_ytest = original_ytest.values

train_unique_label, train_counts_label = np.unique(original_ytrain, return_counts=True)
test_unique_label, test_counts_label = np.unique(original_ytest, return_counts=True)

print('Распределение классов: \n')
print("Обучающий набор:", train_counts_label/ len(original_ytrain))
print("Тестовый набор:", test_counts_label/ len(original_ytest))

# Random Under-Sampling
print("Балансировка данных...")
df = df.sample(frac=1)

fraud_df = df.loc[df['Class'] == 1]
non_fraud_df = df.loc[df['Class'] == 0][:492]

normal_distributed_df = pd.concat([fraud_df, non_fraud_df])
new_df = normal_distributed_df.sample(frac=1, random_state=42)

print("Размер сбалансированной выборки:", new_df.shape)
print("Первые 5 строк:")
print(new_df.head())

# Распределение классов в подвыборке
print('Распределение классов в подвыборке')
class_dist = new_df['Class'].value_counts()/len(new_df)
print(class_dist)

plt.figure(figsize=(8, 6))
sns.countplot(x='Class', data=new_df, palette=colors)
plt.title('Распределение классов (сбалансированная выборка)', fontsize=14)
plt.savefig('output/balanced_class_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Матрица корреляций
print("Построение матрицы корреляций...")
plt.figure(figsize=(20, 24))
sub_sample_corr = new_df.corr()
sns.heatmap(sub_sample_corr, cmap='coolwarm_r', annot_kws={'size':8})
plt.title("Матрица корреляций сбалансированной подвыборки", fontsize=16)
plt.savefig('output/correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

print("Все графики сохранены в папку 'output/'")