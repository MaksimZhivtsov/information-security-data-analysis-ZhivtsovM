import polars as pl
import pandas as pd
import bottleneck as bn
import numpy as np
#  ============
#  |  Polars  |
#  ============
#1
print("\n.1Считывание датасета из файла train.csv")
df_polars = pl.read_csv('train.csv')
#2
print("\n.2Выведите основную информацию о датасете: информацию о типах данных, число пропусков, средние значения и т.д.")

print(df_polars)
print(df_polars.describe())
#3
print("\n3.Подсчет количества пассажиров каждого класса")

pclass_counts = df_polars.group_by('Pclass').agg(pl.count().alias('count'))
print(pclass_counts)
#4
print("\n4. Вывод количества выживших мужчин и женщин на корабле")

survived_by_sex = df_polars.filter(pl.col('Survived') == 1).group_by('Sex').agg(pl.count().alias('survived_count'))
print(survived_by_sex)
#5
print("\n5. Вывод части таблицы с пассажирами, возраст которых больше 44 лет")

passengers_over_44 = df_polars.filter(pl.col('Age') > 44)
print(passengers_over_44.head(10))
#  =============================
#  | Ускорение работы с pandas |
#  =============================
#1
print("\n1.Считывание датасета из файла train.csv (это данные о выживаемости на Титанике) с помощью pandas")

df_pandas = pd.read_csv('train.csv')
#2
print("\n2.Подсчет среднего возраста пассажиров и его стандартное отклонение с помощью bottleneck")

mean_age = bn.nanmean(df_pandas['Age'].values)
std_age = bn.nanstd(df_pandas['Age'].values)
print(f"Средний возраст: {mean_age:.2f}")
print(f"Стандартное отклонение возраста: {std_age:.2f}")
#3
print("\n3. Создание столбца Fare_new и умножение")

df_pandas['Fare_new'] = np.where(df_pandas['Pclass'].isin([1, 2]), df_pandas['Fare'] * 1.3, df_pandas['Fare'] * 1.1)
print(df_pandas[['Pclass', 'Fare', 'Fare_new']].head())

#  =============================
#  | Оптимизация типов pandas  |
#  =============================

#1
df_housing = pd.read_csv('Housing.csv')
print(f"Потребление памяти до оптимизации: {df_housing.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")


#Уменьшим численные значения на более компактные типы (int8,16,32) за место int64, с float64 то же самое 
# Если количество уникальных значений меньше 0,5 от общего количества строк,преобразуем в категориальный тип.Это ОЧЕНЬ сильно сэкономит память.

#
def optimize_dtypes(df):
    """
    Функция для оптимизации типов данных в DataFrame
    """
    df_optimized = df.copy()
    
    for col in df_optimized.columns:
        col_type = df_optimized[col].dtype
        
        if col_type in ['int64', 'float64']:
            c_min = df_optimized[col].min()
            c_max = df_optimized[col].max()
            
            if col_type == 'int64':
                if c_min > 0:
                    if c_max < 255:
                        df_optimized[col] = df_optimized[col].astype(np.uint8)
                    elif c_max < 65535:
                        df_optimized[col] = df_optimized[col].astype(np.uint16)
                    elif c_max < 4294967295:
                        df_optimized[col] = df_optimized[col].astype(np.uint32)
                    else:
                        df_optimized[col] = df_optimized[col].astype(np.uint64)
                else:
                    if c_min > -128 and c_max < 127:
                        df_optimized[col] = df_optimized[col].astype(np.int8)
                    elif c_min > -32768 and c_max < 32767:
                        df_optimized[col] = df_optimized[col].astype(np.int16)
                    elif c_min > -2147483648 and c_max < 2147483647:
                        df_optimized[col] = df_optimized[col].astype(np.int32)
                    else:
                        df_optimized[col] = df_optimized[col].astype(np.int64)
            
            else:
                df_optimized[col] = df_optimized[col].astype(np.float32)
        elif col_type == 'object':
            if df_optimized[col].nunique() / len(df_optimized[col]) < 0.5:
                df_optimized[col] = df_optimized[col].astype('category')
    return df_optimized

df_housing_optimized = optimize_dtypes(df_housing) #применение оптимизации
print(f"\nПотребление памяти после оптимизации: {df_housing_optimized.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")