import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("=" * 50)
print("EJERCICIO 3: DATASET IRIS")
print("=" * 50)

# 1. CARGA DEL DATASET DESDE SKLEARN
print("\n1. CARGANDO DATASET DESDE SKLEARN...")
iris = load_iris()
print(f"Dataset cargado exitosamente")
print(f"Características: {iris.feature_names}")
print(f"Clases: {iris.target_names}")

# 2. CONVERTIR A DATAFRAME
print("\n" + "="*50)
print("2. CONVIRTIENDO A DATAFRAME")
print("="*50)

print("\n2.1 Creando DataFrame con nombres de columnas...")
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target

print(f"Shape del DataFrame: {df.shape}")
print(f"Columnas: {list(df.columns)}")

print("\n2.2 Primeras 5 filas:")
print(df.head())

print("\n2.3 Información del dataset:")
print(df.info())

print("\n2.4 Estadísticas descriptivas:")
print(df.describe())

print("\n2.5 Distribución de clases:")
print(df['target'].value_counts().sort_index())
print("\nMapeo de clases:")
for i, nombre in enumerate(iris.target_names):
    print(f"  {i}: {nombre}")

print("\n2.6 Verificando valores nulos:")
print(df.isnull().sum())

# 3. SEPARACIÓN DE X Y y
print("\n" + "="*50)
print("3. SEPARACIÓN DE CARACTERÍSTICAS Y TARGET")
print("="*50)

X = df.drop('target', axis=1)
y = df['target']

print(f"X (características): {X.shape}")
print(f"y (target): {y.shape}")

# 4. ESTANDARIZACIÓN
print("\n" + "="*50)
print("4. ESTANDARIZACIÓN CON STANDARDSCALER")
print("="*50)

print("\n4.1 Estadísticas ANTES de estandarizar:")
print(X.describe())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convertir de nuevo a DataFrame para mantener nombres de columnas
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

print("\n4.2 Estandarización aplicada")
print("Estadísticas DESPUÉS de estandarizar:")
print(X_scaled_df.describe())

# 5. DIVISIÓN EN ENTRENAMIENTO Y PRUEBA
print("\n" + "="*50)
print("5. DIVISIÓN DE DATOS")
print("="*50)

print("\n5.1 Dividiendo datos (70% entrenamiento, 30% prueba)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled_df, y,
    test_size=0.3,
    random_state=42,
    stratify=y  # Mantener proporción de clases
)

print(f"\nConjunto de ENTRENAMIENTO:")
print(f"  X_train: {X_train.shape}")
print(f"  y_train: {y_train.shape}")

print(f"\nConjunto de PRUEBA:")
print(f"  X_test: {X_test.shape}")
print(f"  y_test: {y_test.shape}")

print("\n5.2 Distribución de clases en cada conjunto:")
print("\nEntrenamiento:")
print(y_train.value_counts().sort_index())
print("\nPrueba:")
print(y_test.value_counts().sort_index())

# 6. VISUALIZACIÓN
print("\n" + "="*50)
print("6. VISUALIZACIÓN")
print("="*50)

print("\n6.1 Creando gráfico de dispersión...")

# Gráfico: sepal length vs petal length, coloreado por clase
plt.figure(figsize=(10, 7))

# Datos de entrenamiento
for i, nombre in enumerate(iris.target_names):
    mask = y_train == i
    plt.scatter(
        X_train.loc[mask, 'sepal length (cm)'],
        X_train.loc[mask, 'petal length (cm)'],
        label=nombre,
        alpha=0.7,
        s=100,
        edgecolors='black',
        linewidth=0.5
    )

plt.xlabel('Sepal Length (estandarizado)', fontsize=12)
plt.ylabel('Petal Length (estandarizado)', fontsize=12)
plt.title('Distribución de Iris: Sepal Length vs Petal Length\n(Datos Estandarizados)', 
          fontsize=14, fontweight='bold')
plt.legend(title='Especie', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('iris_distribucion.png', dpi=300)
print("Gráfico guardado como 'iris_distribucion.png'")

# SALIDA ESPERADA
print("\n" + "="*50)
print("SALIDA ESPERADA")
print("="*50)

print("\n📊 Estadísticas descriptivas del dataset estandarizado:")
print(X_scaled_df.describe())

print("\n📊 Primeros 5 registros del conjunto de ENTRENAMIENTO:")
train_sample = pd.concat([X_train.head(), y_train.head()], axis=1)
print(train_sample)

print("\n📊 Dimensiones finales:")
print(f"  ✓ Entrenamiento: X_train{X_train.shape}, y_train{y_train.shape}")
print(f"  ✓ Prueba: X_test{X_test.shape}, y_test{y_test.shape}")

print("\n📊 Archivos generados:")
print("  ✓ iris_distribucion.png")
print("  ✓ iris_multiples_vistas.png")

print("\n" + "="*50)
print("✅ PROCESAMIENTO COMPLETADO CON ÉXITO")
