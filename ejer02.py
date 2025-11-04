"""
================================================================================
EJERCICIO 2: PROCESAMIENTO DEL DATASET "STUDENT PERFORMANCE"
================================================================================
Objetivo: Procesar los datos para un modelo que prediga la nota final (G3)

Autor: Actividad Individual - Machine Learning
Dataset: student-mat.csv (Kaggle: Student Alcohol Consumption)
================================================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*70)
print("EJERCICIO 2: PROCESAMIENTO DATASET STUDENT PERFORMANCE")
print("="*70)

# ============================================================================
# 1. CARGA Y ANÁLISIS INICIAL DEL DATASET
# ============================================================================
print("\n" + "="*70)
print("1. CARGA Y ANÁLISIS INICIAL DEL DATASET")
print("="*70)

# Cargar el dataset (usar sep=';' por el formato del archivo)
df = pd.read_csv('student-mat.csv', sep=';')

print(f"\n✓ Dataset cargado correctamente")
print(f"  Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")

# Mostrar primeras filas
print(f"\n\nPrimeras 3 filas del dataset:")
print(df.head(3))

# Información general
print(f"\n\nInformación del dataset:")
print(df.info())

# Identificar variables categóricas y numéricas
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"\n\n📊 VARIABLES CATEGÓRICAS ({len(categorical_cols)}):")
for col in categorical_cols:
    valores = df[col].unique()
    print(f"  • {col:12} -> {len(valores)} categorías: {list(valores)[:6]}")

print(f"\n\n🔢 VARIABLES NUMÉRICAS ({len(numerical_cols)}):")
for col in numerical_cols:
    print(f"  • {col:12} -> rango [{df[col].min()}, {df[col].max()}]")


# ============================================================================
# 2. LIMPIEZA DE DATOS
# ============================================================================
print("\n" + "="*70)
print("2. LIMPIEZA DE DATOS")
print("="*70)

# Verificar duplicados
duplicados_antes = df.duplicated().sum()
print(f"\n✓ Duplicados encontrados: {duplicados_antes}")

if duplicados_antes > 0:
    df = df.drop_duplicates()
    print(f"  → Eliminados {duplicados_antes} duplicados")
    print(f"  → Nuevas dimensiones: {df.shape}")
else:
    print(f"  → No hay duplicados en el dataset")

# Verificar valores nulos
valores_nulos = df.isnull().sum()
print(f"\n✓ Verificación de valores nulos:")
if valores_nulos.sum() == 0:
    print("  → No hay valores nulos ✓")
else:
    print(valores_nulos[valores_nulos > 0])

# Verificar valores inconsistentes en variables clave
print(f"\n✓ Verificación de valores inconsistentes:")
print(f"  • G3 (nota final): min={df['G3'].min()}, max={df['G3'].max()}")
print(f"  • Absences: min={df['absences'].min()}, max={df['absences'].max()}")
print(f"  • Age: min={df['age'].min()}, max={df['age'].max()}")

# Filas después de limpieza
print(f"\n✓ Filas después de limpieza: {df.shape[0]}")

# Guardar dataset limpio
df_clean = df.copy()


# ============================================================================
# 3. ONE HOT ENCODING - Variables Categóricas
# ============================================================================
print("\n" + "="*70)
print("3. ONE HOT ENCODING - VARIABLES CATEGÓRICAS")
print("="*70)

# Variables categóricas a codificar
categorical_cols = ['school', 'sex', 'address', 'famsize', 'Pstatus', 
                   'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup', 
                   'famsup', 'paid', 'activities', 'nursery', 'higher', 
                   'internet', 'romantic']

print(f"\n✓ Aplicando One Hot Encoding a {len(categorical_cols)} variables...")
print(f"  Variables: {categorical_cols}")

# Aplicar One Hot Encoding
df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, 
                            drop_first=False, dtype=int)

print(f"\n  → Dimensiones ANTES del encoding: {df_clean.shape}")
print(f"  → Dimensiones DESPUÉS del encoding: {df_encoded.shape}")
print(f"  → Se crearon {df_encoded.shape[1] - df_clean.shape[1] + len(categorical_cols)} nuevas columnas")

# Mostrar ejemplo de encoding
print(f"\n  Ejemplo - Variable 'sex':")
print(f"    Original: {df_clean['sex'].unique()}")
sex_cols = [col for col in df_encoded.columns if col.startswith('sex_')]
print(f"    Encoded: {sex_cols}")

print(f"\n  Ejemplo - Variable 'school':")
print(f"    Original: {df_clean['school'].unique()}")
school_cols = [col for col in df_encoded.columns if col.startswith('school_')]
print(f"    Encoded: {school_cols}")


# ============================================================================
# 4. NORMALIZACIÓN - Variables Numéricas
# ============================================================================
print("\n" + "="*70)
print("4. NORMALIZACIÓN - VARIABLES NUMÉRICAS")
print("="*70)

# Variables a normalizar según instrucciones del ejercicio
cols_to_normalize = ['age', 'absences', 'G1', 'G2']

print(f"\n✓ Normalizando {len(cols_to_normalize)} variables numéricas...")
print(f"  Variables: {cols_to_normalize}")
print(f"  Método: StandardScaler (media=0, desviación estándar=1)")

# Estadísticas antes de normalizar
print(f"\n  📊 Estadísticas ANTES de normalizar:")
print(df_encoded[cols_to_normalize].describe())

# Aplicar StandardScaler
scaler = StandardScaler()
df_encoded[cols_to_normalize] = scaler.fit_transform(df_encoded[cols_to_normalize])

# Estadísticas después de normalizar
print(f"\n  📊 Estadísticas DESPUÉS de normalizar:")
print(df_encoded[cols_to_normalize].describe())


# ============================================================================
# 5. SEPARACIÓN DE DATOS - X (características) y y (objetivo)
# ============================================================================
print("\n" + "="*70)
print("5. SEPARACIÓN DE DATOS - X e y")
print("="*70)

# Separar características (X) y variable objetivo (y)
X = df_encoded.drop('G3', axis=1)
y = df_encoded['G3']

print(f"\n✓ Separación completada:")
print(f"  • X (características): {X.shape}")
print(f"  • y (objetivo G3): {y.shape}")
print(f"  • Total de características: {X.shape[1]}")

print(f"\n  Primeras columnas de X:")
print(f"  {list(X.columns[:10])}")


# ============================================================================
# 6. DIVISIÓN ENTRENAMIENTO/PRUEBA (80/20)
# ============================================================================
print("\n" + "="*70)
print("6. DIVISIÓN ENTRENAMIENTO/PRUEBA (80/20)")
print("="*70)

# Dividir en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✓ División completada:")
print(f"  • Entrenamiento: {X_train.shape[0]} muestras ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"  • Prueba: {X_test.shape[0]} muestras ({X_test.shape[0]/len(df)*100:.1f}%)")

print(f"\n  📊 Estadísticas de G3 (variable objetivo):")
print(f"  • Train - Media: {y_train.mean():.2f}, Std: {y_train.std():.2f}")
print(f"  • Test  - Media: {y_test.mean():.2f}, Std: {y_test.std():.2f}")

# Guardar datasets procesados
print(f"\n✓ Guardando datasets procesados...")
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False, header=['G3'])
y_test.to_csv('y_test.csv', index=False, header=['G3'])
print(f"  → X_train.csv, X_test.csv, y_train.csv, y_test.csv")


# ============================================================================
# 7. RETO ADICIONAL: ANÁLISIS DE CORRELACIÓN ENTRE G1, G2 y G3
# ============================================================================
print("\n" + "="*70)
print("🎯 RETO ADICIONAL: ANÁLISIS DE CORRELACIÓN ENTRE G1, G2 y G3")
print("="*70)

# Extraer las notas del dataset ORIGINAL (sin normalizar para mejor interpretación)
grades = df[['G1', 'G2', 'G3']]

# Calcular matriz de correlación
correlation_matrix = grades.corr()

print("\n📊 MATRIZ DE CORRELACIÓN:")
print(correlation_matrix)

print("\n\n🔍 INTERPRETACIÓN DE CORRELACIONES:")
corr_g1_g2 = correlation_matrix.loc['G1', 'G2']
corr_g1_g3 = correlation_matrix.loc['G1', 'G3']
corr_g2_g3 = correlation_matrix.loc['G2', 'G3']

print(f"  • Correlación G1-G2: {corr_g1_g2:.4f}")
print(f"  • Correlación G1-G3: {corr_g1_g3:.4f}")
print(f"  • Correlación G2-G3: {corr_g2_g3:.4f}")

print("\n\n💡 ANÁLISIS DETALLADO:")

if corr_g2_g3 > 0.8:
    print(f"  ✓ G2-G3 tiene correlación MUY ALTA ({corr_g2_g3:.2f})")
    print("    → La nota del segundo período es un EXCELENTE predictor de la nota final")
    print(f"    → Explica aproximadamente el {corr_g2_g3**2*100:.1f}% de la varianza de G3")
    
if corr_g1_g3 > 0.7:
    print(f"\n  ✓ G1-G3 tiene correlación ALTA ({corr_g1_g3:.2f})")
    print("    → La nota del primer período también predice bien la nota final")
    print(f"    → Explica aproximadamente el {corr_g1_g3**2*100:.1f}% de la varianza de G3")

if corr_g1_g2 > 0.8:
    print(f"\n  ✓ G1-G2 tiene correlación MUY ALTA ({corr_g1_g2:.2f})")
    print("    → Los estudiantes tienden a mantener su rendimiento entre períodos")
    print("    → Alta consistencia en el desempeño académico")

# Estadísticas descriptivas de las notas
print("\n\n📈 ESTADÍSTICAS DESCRIPTIVAS DE LAS NOTAS:")
print(grades.describe())

# Análisis de estudiantes con G3 = 0
print("\n\n📉 ESTUDIANTES CON NOTA FINAL = 0:")
estudiantes_cero = df[df['G3'] == 0]
print(f"  • Cantidad: {len(estudiantes_cero)} estudiantes ({len(estudiantes_cero)/len(df)*100:.1f}%)")
if len(estudiantes_cero) > 0:
    print(f"  • G1 promedio de estos estudiantes: {estudiantes_cero['G1'].mean():.2f}")
    print(f"  • G2 promedio de estos estudiantes: {estudiantes_cero['G2'].mean():.2f}")
    print("  • Observación: Hay un deterioro progresivo del rendimiento (G1 → G2 → G3)")


# ============================================================================
# 8. VISUALIZACIONES
# ============================================================================
print("\n" + "="*70)
print("8. GENERANDO VISUALIZACIONES")
print("="*70)

# Figura 1: Análisis de correlación completo
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Análisis de Correlación - Notas Estudiantiles (G1, G2, G3)', 
             fontsize=16, fontweight='bold')

# 1. Heatmap de correlación
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, 
            fmt='.3f', ax=axes[0, 0])
axes[0, 0].set_title('Matriz de Correlación', fontsize=12, fontweight='bold')

# 2. Scatter G1 vs G3
axes[0, 1].scatter(df['G1'], df['G3'], alpha=0.5, s=50, c='blue', edgecolors='black')
axes[0, 1].plot([0, 20], [0, 20], 'r--', linewidth=2, label='Línea perfecta')
axes[0, 1].set_xlabel('G1 (Primera nota)', fontsize=11)
axes[0, 1].set_ylabel('G3 (Nota final)', fontsize=11)
axes[0, 1].set_title(f'G1 vs G3 - Correlación: {corr_g1_g3:.3f}', 
                     fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Scatter G2 vs G3
axes[1, 0].scatter(df['G2'], df['G3'], alpha=0.5, s=50, c='green', edgecolors='black')
axes[1, 0].plot([0, 20], [0, 20], 'r--', linewidth=2, label='Línea perfecta')
axes[1, 0].set_xlabel('G2 (Segunda nota)', fontsize=11)
axes[1, 0].set_ylabel('G3 (Nota final)', fontsize=11)
axes[1, 0].set_title(f'G2 vs G3 - Correlación: {corr_g2_g3:.3f}', 
                     fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. Box plots comparativos
box_data = [df['G1'], df['G2'], df['G3']]
bp = axes[1, 1].boxplot(box_data, labels=['G1', 'G2', 'G3'], patch_artist=True,
                         boxprops=dict(facecolor='lightblue', alpha=0.7),
                         medianprops=dict(color='red', linewidth=2))
axes[1, 1].set_ylabel('Nota', fontsize=11)
axes[1, 1].set_title('Distribución de Notas por Período', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='y')
axes[1, 1].set_ylim(-1, 21)

plt.tight_layout()
plt.savefig('analisis_correlacion_notas.png', dpi=300, bbox_inches='tight')
print("\n✅ Gráfico guardado: analisis_correlacion_notas.png")


# Figura 2: Regresión lineal
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle('Regresión Lineal - Predicción de Nota Final', 
              fontsize=14, fontweight='bold')

# G1 vs G3 con línea de tendencia
slope1, intercept1, r_value1, p_value1, std_err1 = stats.linregress(df['G1'], df['G3'])
line1 = slope1 * df['G1'] + intercept1

axes2[0].scatter(df['G1'], df['G3'], alpha=0.5, s=40, c='blue', edgecolors='black')
axes2[0].plot(df['G1'], line1, 'r-', linewidth=2, 
              label=f'y = {slope1:.2f}x + {intercept1:.2f}\nR² = {r_value1**2:.3f}')
axes2[0].set_xlabel('G1 (Primera nota)', fontsize=11)
axes2[0].set_ylabel('G3 (Nota final)', fontsize=11)
axes2[0].set_title('Predicción desde G1', fontsize=12, fontweight='bold')
axes2[0].legend()
axes2[0].grid(True, alpha=0.3)

# G2 vs G3 con línea de tendencia
slope2, intercept2, r_value2, p_value2, std_err2 = stats.linregress(df['G2'], df['G3'])
line2 = slope2 * df['G2'] + intercept2

axes2[1].scatter(df['G2'], df['G3'], alpha=0.5, s=40, c='green', edgecolors='black')
axes2[1].plot(df['G2'], line2, 'r-', linewidth=2,
              label=f'y = {slope2:.2f}x + {intercept2:.2f}\nR² = {r_value2**2:.3f}')
axes2[1].set_xlabel('G2 (Segunda nota)', fontsize=11)
axes2[1].set_ylabel('G3 (Nota final)', fontsize=11)
axes2[1].set_title('Predicción desde G2', fontsize=12, fontweight='bold')
axes2[1].legend()
axes2[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('regresion_lineal_notas.png', dpi=300, bbox_inches='tight')
print("✅ Gráfico guardado: regresion_lineal_notas.png")


# ============================================================================
# RESUMEN FINAL
# ============================================================================
print("\n" + "="*70)
print("✅ PROCESAMIENTO COMPLETADO EXITOSAMENTE")
print("="*70)

print("\n📊 RESUMEN DEL PROCESAMIENTO:")
print(f"  • Dataset original: {df.shape[0]} filas × {df.shape[1]} columnas")
print(f"  • Dataset procesado: {df_encoded.shape[0]} filas × {df_encoded.shape[1]} columnas")
print(f"  • One Hot Encoding: {len(categorical_cols)} variables categóricas")
print(f"  • Normalización: {len(cols_to_normalize)} variables numéricas")
print(f"  • Conjunto de entrenamiento: {X_train.shape[0]} muestras")
print(f"  • Conjunto de prueba: {X_test.shape[0]} muestras")

print("\n🎯 CORRELACIONES CLAVE:")
print(f"  • G1-G3: {corr_g1_g3:.4f} (ALTA)")
print(f"  • G2-G3: {corr_g2_g3:.4f} (MUY ALTA - Mejor predictor)")
print(f"  • G1-G2: {corr_g1_g2:.4f} (MUY ALTA - Consistencia)")

print("\n📁 ARCHIVOS GENERADOS:")
print("  • X_train.csv")
print("  • X_test.csv")
print("  • y_train.csv")
print("  • y_test.csv")
print("  • analisis_correlacion_notas.png")
print("  • regresion_lineal_notas.png")

print("\n✅ Datos listos para entrenar modelos de Machine Learning!")
print("="*70)