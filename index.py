import streamlit as st
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import sys
from io import StringIO

# Configuración de la página
st.set_page_config(
    page_title="Procesamiento de Datasets - ML",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #ff7f0e;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("# 📊 Machine Learning")
st.sidebar.markdown("### Procesamiento de Datasets")
st.sidebar.markdown("---")

# Selector de ejercicios
ejercicio = st.sidebar.selectbox(
    "Selecciona un ejercicio:",
    ["🏠 Inicio", "🚢 Ejercicio 01: Titanic", "📚 Ejercicio 02: Student Performance", "🌸 Ejercicio 03: Iris Dataset"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 👨‍💻 Información")
st.sidebar.info("""
**Objetivo:**
Aplicar las etapas del procesamiento de datos en Machine Learning:
- 📥 Carga de datos
- 🧹 Limpieza
- 🔢 Codificación
- 📏 Normalización
- ✂️ División de datos
""")

# ============================================
# PÁGINA DE INICIO
# ============================================
if ejercicio == "🏠 Inicio":
    st.markdown('<div class="main-header">🤖 Procesamiento de Datasets en Machine Learning</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📚 Ejercicio 01")
        st.info("**Dataset del Titanic**\n\nPredicción de supervivencia de pasajeros")
    
    with col2:
        st.markdown("### 📚 Ejercicio 02")
        st.success("**Student Performance**\n\nPredicción de notas finales (G3)")
    
    with col3:
        st.markdown("### 📚 Ejercicio 03")
        st.success("**Iris Dataset**\n\nClasificación de especies de flores")
    
    st.markdown("---")
    
    st.markdown("### 📚 ¿Qué aprenderás?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### Técnicas de Preprocesamiento
        - ✅ Carga y exploración de datos
        - ✅ Tratamiento de valores nulos
        - ✅ Eliminación de columnas irrelevantes
        - ✅ Detección de duplicados
        """)
    
    with col2:
        st.markdown("""
        #### Preparación para ML
        - ✅ Codificación de variables categóricas
        - ✅ Estandarización de variables numéricas
        - ✅ División en Train/Test
        - ✅ Validación de resultados
        """)

# ============================================
# EJERCICIO 01: TITANIC
# ============================================
elif ejercicio == "🚢 Ejercicio 01: Titanic":
    st.markdown('<div class="main-header">🚢 Ejercicio 01: Análisis del Dataset Titanic</div>', unsafe_allow_html=True)
    
    st.markdown("""
    **Objetivo:** Preparar los datos para un modelo que prediga la supervivencia de los pasajeros del Titanic.
    """)
    
    # Botón para ejecutar el procesamiento
    if st.button("▶️ Ejecutar Procesamiento Completo", type="primary", use_container_width=True):
        
        try:
            # Cargar dataset
            dataset = pd.read_csv("Titanic_dataset.csv")
            
            # ============================================
            # 1. CARGA DEL DATASET
            # ============================================
            st.markdown('<div class="sub-header">📥 PASO 1: Carga del Dataset</div>', unsafe_allow_html=True)
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Filas", dataset.shape[0])
            col2.metric("Columnas", dataset.shape[1])
            col3.metric("Valores Nulos", dataset.isnull().sum().sum())
            col4.metric("Duplicados", dataset.duplicated().sum())
            
            with st.expander("📋 Ver Dataset Original (primeras 10 filas)"):
                st.dataframe(dataset.head(10), use_container_width=True)
            
            with st.expander("📊 Información del Dataset"):
                buffer = StringIO()
                dataset.info(buf=buffer)
                st.text(buffer.getvalue())
            
            with st.expander("📈 Estadísticas Descriptivas"):
                st.dataframe(dataset.describe(), use_container_width=True)
            
            with st.expander("🔍 Valores Nulos por Columna"):
                null_df = pd.DataFrame({
                    'Columna': dataset.columns,
                    'Valores Nulos': dataset.isnull().sum().values,
                    'Porcentaje': (dataset.isnull().sum().values / len(dataset) * 100).round(2)
                })
                st.dataframe(null_df, use_container_width=True)
            
            # ============================================
            # 2. LIMPIEZA DE DATOS
            # ============================================
            st.markdown('<div class="sub-header">🧹 PASO 2: Limpieza de Datos</div>', unsafe_allow_html=True)
            
            columnas_a_eliminar = ['Name', 'Ticket', 'Cabin']
            dataset_limpio = dataset.drop(columns=columnas_a_eliminar)
            
            st.success(f"✅ Columnas eliminadas: {', '.join(columnas_a_eliminar)}")
            st.info(f"📊 Columnas restantes ({dataset_limpio.shape[1]}): {', '.join(dataset_limpio.columns)}")
            
            # ============================================
            # 3. IMPUTACIÓN DE VALORES NULOS
            # ============================================
            st.markdown('<div class="sub-header">💉 PASO 3: Imputación de Valores Nulos</div>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("##### Age (Media)")
                nulos_antes = dataset_limpio['Age'].isnull().sum()
                imputer_age = SimpleImputer(missing_values=np.nan, strategy='mean')
                dataset_limpio['Age'] = imputer_age.fit_transform(dataset_limpio[['Age']])
                nulos_despues = dataset_limpio['Age'].isnull().sum()
                st.metric("Valores Nulos", nulos_despues, f"-{nulos_antes}")
            
            with col2:
                st.markdown("##### Fare (Media)")
                nulos_antes = dataset_limpio['Fare'].isnull().sum()
                imputer_fare = SimpleImputer(missing_values=np.nan, strategy='mean')
                dataset_limpio['Fare'] = imputer_fare.fit_transform(dataset_limpio[['Fare']])
                nulos_despues = dataset_limpio['Fare'].isnull().sum()
                st.metric("Valores Nulos", nulos_despues, f"-{nulos_antes}")
            
            with col3:
                st.markdown("##### Embarked (Moda)")
                nulos_antes = dataset_limpio['Embarked'].isnull().sum()
                imputer_embarked = SimpleImputer(missing_values=np.nan, strategy='most_frequent')
                dataset_limpio['Embarked'] = imputer_embarked.fit_transform(dataset_limpio[['Embarked']]).ravel()
                nulos_despues = dataset_limpio['Embarked'].isnull().sum()
                st.metric("Valores Nulos", nulos_despues, f"-{nulos_antes}")
            
            st.success("✅ Todos los valores nulos han sido imputados correctamente")
            
            # ============================================
            # 4. CODIFICACIÓN DE VARIABLES CATEGÓRICAS
            # ============================================
            st.markdown('<div class="sub-header">🔢 PASO 4: Codificación de Variables Categóricas</div>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("##### Sex")
                st.write("Antes:", dataset_limpio['Sex'].unique())
                le_sex = LabelEncoder()
                dataset_limpio['Sex'] = le_sex.fit_transform(dataset_limpio['Sex'])
                st.write("Después:", dataset_limpio['Sex'].unique())
                st.caption("female=0, male=1")
            
            with col2:
                st.markdown("##### Embarked")
                st.write("Antes:", dataset_limpio['Embarked'].unique())
                le_embarked = LabelEncoder()
                dataset_limpio['Embarked'] = le_embarked.fit_transform(dataset_limpio['Embarked'])
                st.write("Después:", dataset_limpio['Embarked'].unique())
                st.caption("C=0, Q=1, S=2")
            
            with col3:
                st.markdown("##### AgeGroup")
                st.write("Antes:", dataset_limpio['AgeGroup'].unique())
                le_agegroup = LabelEncoder()
                dataset_limpio['AgeGroup'] = le_agegroup.fit_transform(dataset_limpio['AgeGroup'])
                st.write("Después:", dataset_limpio['AgeGroup'].unique())
                st.caption("Codificado numéricamente")
            
            with st.expander("📋 Ver Dataset después de Codificación (primeras 10 filas)"):
                st.dataframe(dataset_limpio.head(10), use_container_width=True)
            
            # ============================================
            # 5. ESTANDARIZACIÓN Y DIVISIÓN
            # ============================================
            st.markdown('<div class="sub-header">📏 PASO 5: Estandarización y División de Datos</div>', unsafe_allow_html=True)
            
            # Separar X e y
            X = dataset_limpio.drop('Survived', axis=1).values
            y = dataset_limpio['Survived'].values
            
            st.info(f"📊 Variables independientes (X): {X.shape[1]} columnas")
            st.info(f"🎯 Variable dependiente (y): Survived")
            
            # Dividir en Train/Test
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### 🎓 Conjunto de Entrenamiento (70%)")
                st.metric("X_train", f"{X_train.shape[0]} filas × {X_train.shape[1]} columnas")
                st.metric("y_train", f"{y_train.shape[0]} valores")
            
            with col2:
                st.markdown("##### 🧪 Conjunto de Prueba (30%)")
                st.metric("X_test", f"{X_test.shape[0]} filas × {X_test.shape[1]} columnas")
                st.metric("y_test", f"{y_test.shape[0]} valores")
            
            # Estandarizar
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            st.success("✅ Variables estandarizadas con StandardScaler (media=0, desviación=1)")
            
            # ============================================
            # SALIDA ESPERADA
            # ============================================
            st.markdown('<div class="sub-header">📋 SALIDA ESPERADA</div>', unsafe_allow_html=True)
            
            # Tabla con los primeros 5 registros procesados
            columnas_finales = list(dataset_limpio.drop('Survived', axis=1).columns)
            df_procesado = pd.DataFrame(X_train_scaled[:5], columns=columnas_finales)
            df_procesado['Survived'] = y_train[:5]
            
            st.markdown("##### ✅ Primeros 5 registros procesados y estandarizados:")
            st.dataframe(df_procesado, use_container_width=True)
            
            st.markdown("##### ✅ Dimensiones de los conjuntos:")
            
            resultado_df = pd.DataFrame({
                'Conjunto': ['Entrenamiento', 'Prueba'],
                'X shape': [str(X_train_scaled.shape), str(X_test_scaled.shape)],
                'y shape': [str(y_train.shape), str(y_test.shape)],
                'Total muestras': [X_train_scaled.shape[0], X_test_scaled.shape[0]],
                'Porcentaje': ['70%', '30%']
            })
            
            st.dataframe(resultado_df, use_container_width=True)
            
            # Mensaje de éxito
            st.markdown('<div class="success-message">🎉 <b>PROCESAMIENTO COMPLETADO EXITOSAMENTE</b><br>Todos los pasos se ejecutaron correctamente. El dataset está listo para entrenar modelos de Machine Learning.</div>', unsafe_allow_html=True)
            
            # Descargar datos procesados
            col1, col2 = st.columns(2)
            with col1:
                csv_train = pd.DataFrame(X_train_scaled, columns=columnas_finales)
                csv_train['Survived'] = y_train
                st.download_button(
                    label="📥 Descargar Train Set (CSV)",
                    data=csv_train.to_csv(index=False),
                    file_name="titanic_train.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                csv_test = pd.DataFrame(X_test_scaled, columns=columnas_finales)
                csv_test['Survived'] = y_test
                st.download_button(
                    label="📥 Descargar Test Set (CSV)",
                    data=csv_test.to_csv(index=False),
                    file_name="titanic_test.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
        except FileNotFoundError:
            st.error("❌ Error: No se encontró el archivo 'Titanic_dataset.csv'. Por favor, asegúrate de que el archivo esté en la ubicación correcta.")
        except Exception as e:
            st.error(f"❌ Error durante el procesamiento: {str(e)}")
    
    else:
        st.info("👆 Haz clic en el botón '▶️ Ejecutar Procesamiento Completo' para iniciar el análisis del dataset del Titanic.")
        
        # Mostrar preview del dataset
        try:
            dataset = pd.read_csv("Titanic_dataset.csv")
            st.markdown("### 👀 Vista previa del dataset")
            st.dataframe(dataset.head(), use_container_width=True)
        except:
            st.warning("⚠️ No se pudo cargar la vista previa del dataset.")

# ============================================
# EJERCICIO 02: STUDENT PERFORMANCE
# ============================================
elif ejercicio == "📚 Ejercicio 02: Student Performance":
    st.markdown('<div class="main-header">📚 Ejercicio 02: Student Performance</div>', unsafe_allow_html=True)
    
    st.markdown("""
    **Objetivo:** Procesar los datos para un modelo que prediga la **nota final (G3)** de los estudiantes.
    
    **Dataset:** student-mat.csv (Kaggle: Student Alcohol Consumption)
    """)
    
    # Botón para ejecutar el procesamiento
    if st.button("▶️ Ejecutar Procesamiento Completo", type="primary", use_container_width=True):
        
        try:
            # ============================================
            # 1. CARGA Y ANÁLISIS INICIAL
            # ============================================
            st.markdown('<div class="sub-header">📥 PASO 1: Carga y Análisis Inicial</div>', unsafe_allow_html=True)
            
            df = pd.read_csv('student-mat.csv', sep=';')
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Filas", df.shape[0])
            col2.metric("Columnas", df.shape[1])
            col3.metric("Valores Nulos", df.isnull().sum().sum())
            col4.metric("Duplicados", df.duplicated().sum())
            
            # Identificar variables categóricas y numéricas
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"📊 **Variables Categóricas:** {len(categorical_cols)}")
                with st.expander("Ver variables categóricas"):
                    for col in categorical_cols:
                        st.write(f"• **{col}**: {df[col].nunique()} categorías")
            
            with col2:
                st.info(f"🔢 **Variables Numéricas:** {len(numerical_cols)}")
                with st.expander("Ver variables numéricas"):
                    for col in numerical_cols:
                        st.write(f"• **{col}**: rango [{df[col].min()}, {df[col].max()}]")
            
            with st.expander("📋 Ver Dataset Original (primeras 10 filas)"):
                st.dataframe(df.head(10), use_container_width=True)
            
            with st.expander("📊 Estadísticas Descriptivas"):
                st.dataframe(df.describe(), use_container_width=True)
            
            # ============================================
            # 2. LIMPIEZA DE DATOS
            # ============================================
            st.markdown('<div class="sub-header">🧹 PASO 2: Limpieza de Datos</div>', unsafe_allow_html=True)
            
            duplicados_antes = df.duplicated().sum()
            
            if duplicados_antes > 0:
                df = df.drop_duplicates()
                st.success(f"✅ Eliminados {duplicados_antes} duplicados")
            else:
                st.success("✅ No hay duplicados en el dataset")
            
            valores_nulos = df.isnull().sum()
            if valores_nulos.sum() == 0:
                st.success("✅ No hay valores nulos en el dataset")
            else:
                st.warning("⚠️ Se encontraron valores nulos")
                st.dataframe(valores_nulos[valores_nulos > 0])
            
            st.info(f"📊 Dataset limpio: {df.shape[0]} filas × {df.shape[1]} columnas")
            
            df_clean = df.copy()
            
            # ============================================
            # 3. ONE HOT ENCODING
            # ============================================
            st.markdown('<div class="sub-header">🔢 PASO 3: One Hot Encoding</div>', unsafe_allow_html=True)
            
            categorical_to_encode = ['school', 'sex', 'address', 'famsize', 'Pstatus', 
                                    'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup', 
                                    'famsup', 'paid', 'activities', 'nursery', 'higher', 
                                    'internet', 'romantic']
            
            st.info(f"🎯 Codificando {len(categorical_to_encode)} variables categóricas...")
            
            df_encoded = pd.get_dummies(df_clean, columns=categorical_to_encode, 
                                       drop_first=False, dtype=int)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Dimensiones ANTES", f"{df_clean.shape[1]} columnas")
            col2.metric("Dimensiones DESPUÉS", f"{df_encoded.shape[1]} columnas")
            col3.metric("Columnas Creadas", df_encoded.shape[1] - df_clean.shape[1] + len(categorical_to_encode))
            
            with st.expander("📋 Ver ejemplo de encoding (variable 'sex')"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Antes:**")
                    st.write(df_clean['sex'].unique())
                with col2:
                    st.write("**Después:**")
                    sex_cols = [col for col in df_encoded.columns if col.startswith('sex_')]
                    st.write(sex_cols)
            
            # ============================================
            # 4. NORMALIZACIÓN
            # ============================================
            st.markdown('<div class="sub-header">📏 PASO 4: Normalización</div>', unsafe_allow_html=True)
            
            cols_to_normalize = ['age', 'absences', 'G1', 'G2']
            
            st.info(f"🎯 Normalizando {len(cols_to_normalize)} variables: {cols_to_normalize}")
            st.caption("Método: StandardScaler (media=0, desviación estándar=1)")
            
            with st.expander("📊 Estadísticas ANTES de normalizar"):
                st.dataframe(df_encoded[cols_to_normalize].describe())
            
            scaler = StandardScaler()
            df_encoded[cols_to_normalize] = scaler.fit_transform(df_encoded[cols_to_normalize])
            
            with st.expander("📊 Estadísticas DESPUÉS de normalizar"):
                st.dataframe(df_encoded[cols_to_normalize].describe())
            
            st.success("✅ Normalización completada exitosamente")
            
            # ============================================
            # 5. SEPARACIÓN X e y
            # ============================================
            st.markdown('<div class="sub-header">✂️ PASO 5: Separación de Datos (X e y)</div>', unsafe_allow_html=True)
            
            X = df_encoded.drop('G3', axis=1)
            y = df_encoded['G3']
            
            col1, col2 = st.columns(2)
            col1.metric("X (características)", f"{X.shape[0]} × {X.shape[1]}")
            col2.metric("y (objetivo G3)", f"{y.shape[0]} valores")
            
            st.success(f"✅ Total de características: {X.shape[1]}")
            
            # ============================================
            # 6. DIVISIÓN TRAIN/TEST
            # ============================================
            st.markdown('<div class="sub-header">🎯 PASO 6: División Entrenamiento/Prueba (80/20)</div>', unsafe_allow_html=True)
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### 🎓 Conjunto de Entrenamiento (80%)")
                st.metric("X_train", f"{X_train.shape[0]} × {X_train.shape[1]}")
                st.metric("y_train", f"{y_train.shape[0]} valores")
                st.metric("Media G3", f"{y_train.mean():.2f}")
            
            with col2:
                st.markdown("##### 🧪 Conjunto de Prueba (20%)")
                st.metric("X_test", f"{X_test.shape[0]} × {X_test.shape[1]}")
                st.metric("y_test", f"{y_test.shape[0]} valores")
                st.metric("Media G3", f"{y_test.mean():.2f}")
            
            st.success("✅ División completada exitosamente")
            
            # ============================================
            # 7. RETO ADICIONAL: CORRELACIÓN
            # ============================================
            st.markdown('<div class="sub-header">🎯 RETO ADICIONAL: Análisis de Correlación G1-G2-G3</div>', unsafe_allow_html=True)
            
            grades = df[['G1', 'G2', 'G3']]
            correlation_matrix = grades.corr()
            
            corr_g1_g2 = correlation_matrix.loc['G1', 'G2']
            corr_g1_g3 = correlation_matrix.loc['G1', 'G3']
            corr_g2_g3 = correlation_matrix.loc['G2', 'G3']
            
            col1, col2, col3 = st.columns(3)
            col1.metric("G1-G2", f"{corr_g1_g2:.4f}", "MUY ALTA")
            col2.metric("G1-G3", f"{corr_g1_g3:.4f}", "ALTA")
            col3.metric("G2-G3", f"{corr_g2_g3:.4f}", "MUY ALTA ⭐")
            
            st.success(f"✅ **G2 es el mejor predictor de G3** con correlación de {corr_g2_g3:.4f} (explica el {corr_g2_g3**2*100:.1f}% de la varianza)")
            
            # Visualización de correlación
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                       square=True, linewidths=1, fmt='.3f', ax=ax)
            ax.set_title('Matriz de Correlación - Notas G1, G2, G3', fontsize=14, fontweight='bold')
            st.pyplot(fig)
            plt.close()
            
            # Análisis de estudiantes con G3 = 0
            estudiantes_cero = df[df['G3'] == 0]
            if len(estudiantes_cero) > 0:
                st.warning(f"⚠️ **{len(estudiantes_cero)} estudiantes ({len(estudiantes_cero)/len(df)*100:.1f}%)** obtuvieron G3 = 0")
                col1, col2 = st.columns(2)
                col1.metric("G1 promedio", f"{estudiantes_cero['G1'].mean():.2f}")
                col2.metric("G2 promedio", f"{estudiantes_cero['G2'].mean():.2f}")
                st.info("📉 Se observa un deterioro progresivo del rendimiento (G1 → G2 → G3)")
            
            # ============================================
            # SALIDA ESPERADA
            # ============================================
            st.markdown('<div class="sub-header">📋 SALIDA ESPERADA</div>', unsafe_allow_html=True)
            
            st.markdown("##### ✅ Primeros 5 registros del conjunto de entrenamiento:")
            df_resultado = pd.DataFrame(X_train.head(5))
            df_resultado['G3'] = y_train.head(5).values
            st.dataframe(df_resultado, use_container_width=True)
            
            st.markdown("##### ✅ Resumen de dimensiones:")
            resultado_df = pd.DataFrame({
                'Conjunto': ['Entrenamiento', 'Prueba', 'Total'],
                'Muestras': [X_train.shape[0], X_test.shape[0], len(df)],
                'Características': [X_train.shape[1], X_test.shape[1], X.shape[1]],
                'Porcentaje': ['80%', '20%', '100%']
            })
            st.dataframe(resultado_df, use_container_width=True)
            
            # Mensaje de éxito final
            st.markdown('<div class="success-message">🎉 <b>PROCESAMIENTO COMPLETADO EXITOSAMENTE</b><br>El dataset Student Performance está listo para entrenar modelos de Machine Learning.</div>', unsafe_allow_html=True)
            
            # Descargar datos procesados
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.download_button(
                    label="📥 X_train.csv",
                    data=X_train.to_csv(index=False),
                    file_name="student_X_train.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col2:
                st.download_button(
                    label="📥 X_test.csv",
                    data=X_test.to_csv(index=False),
                    file_name="student_X_test.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col3:
                st.download_button(
                    label="📥 y_train.csv",
                    data=y_train.to_csv(index=False, header=['G3']),
                    file_name="student_y_train.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col4:
                st.download_button(
                    label="📥 y_test.csv",
                    data=y_test.to_csv(index=False, header=['G3']),
                    file_name="student_y_test.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
        except FileNotFoundError:
            st.error("❌ Error: No se encontró el archivo 'student-mat.csv'. Por favor, asegúrate de que el archivo esté en la ubicación correcta.")
        except Exception as e:
            st.error(f"❌ Error durante el procesamiento: {str(e)}")
            st.exception(e)
    
    else:
        st.info("👆 Haz clic en el botón '▶️ Ejecutar Procesamiento Completo' para iniciar el análisis del dataset Student Performance.")
        
        # Mostrar preview del dataset
        try:
            df_preview = pd.read_csv("student-mat.csv", sep=';')
            st.markdown("### 👀 Vista previa del dataset")
            st.dataframe(df_preview.head(), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Estudiantes", df_preview.shape[0])
            col2.metric("Variables", df_preview.shape[1])
            col3.metric("Variable Objetivo", "G3 (Nota Final)")
        except:
            st.warning("⚠️ No se pudo cargar la vista previa del dataset. Asegúrate de que 'student-mat.csv' esté en la carpeta del proyecto.")

# ============================================
# EJERCICIO 03: IRIS DATASET
# ============================================
elif ejercicio == "🌸 Ejercicio 03: Iris Dataset":
    st.markdown('<div class="main-header">🌸 Ejercicio 03: Iris Dataset</div>', unsafe_allow_html=True)
    
    st.markdown("""
    **Objetivo:** Procesar el famoso dataset Iris para clasificación de especies de flores.
    
    **Dataset:** Iris (cargado desde scikit-learn)
    
    **Especies:** Setosa, Versicolor, Virginica
    """)
    
    # Botón para ejecutar el procesamiento
    if st.button("▶️ Ejecutar Procesamiento Completo", type="primary", use_container_width=True):
        
        try:
            # ============================================
            # 1. CARGA DEL DATASET
            # ============================================
            st.markdown('<div class="sub-header">📥 PASO 1: Carga del Dataset desde sklearn</div>', unsafe_allow_html=True)
            
            iris = load_iris()
            
            st.success("✅ Dataset Iris cargado exitosamente desde sklearn.datasets")
            
            col1, col2 = st.columns(2)
            with col1:
                st.info("**Características:**")
                for feature in iris.feature_names:
                    st.write(f"• {feature}")
            
            with col2:
                st.info("**Clases (Especies):**")
                for i, target in enumerate(iris.target_names):
                    st.write(f"• {i}: {target}")
            
            # ============================================
            # 2. CONVERTIR A DATAFRAME
            # ============================================
            st.markdown('<div class="sub-header">🔄 PASO 2: Conversión a DataFrame</div>', unsafe_allow_html=True)
            
            df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
            df['target'] = iris.target
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Filas", df.shape[0])
            col2.metric("Columnas", df.shape[1])
            col3.metric("Características", len(iris.feature_names))
            col4.metric("Clases", len(iris.target_names))
            
            with st.expander("📋 Ver primeras 10 filas del dataset"):
                st.dataframe(df.head(10), use_container_width=True)
            
            with st.expander("📊 Información del dataset"):
                buffer = StringIO()
                df.info(buf=buffer)
                st.text(buffer.getvalue())
            
            with st.expander("📈 Estadísticas descriptivas"):
                st.dataframe(df.describe(), use_container_width=True)
            
            # Distribución de clases
            st.markdown("##### 📊 Distribución de Clases")
            class_dist = df['target'].value_counts().sort_index()
            
            col1, col2, col3 = st.columns(3)
            for i, (idx, count) in enumerate(class_dist.items()):
                with [col1, col2, col3][i]:
                    st.metric(f"{iris.target_names[idx]}", count, f"Clase {idx}")
            
            st.success("✅ Dataset balanceado: 50 muestras por clase")
            
            # Verificar valores nulos
            nulos_total = df.isnull().sum().sum()
            if nulos_total == 0:
                st.success("✅ No hay valores nulos en el dataset")
            else:
                st.warning(f"⚠️ Se encontraron {nulos_total} valores nulos")
            
            # ============================================
            # 3. SEPARACIÓN X e y
            # ============================================
            st.markdown('<div class="sub-header">✂️ PASO 3: Separación de Características y Target</div>', unsafe_allow_html=True)
            
            X = df.drop('target', axis=1)
            y = df['target']
            
            col1, col2 = st.columns(2)
            col1.metric("X (características)", f"{X.shape[0]} × {X.shape[1]}")
            col2.metric("y (target)", f"{y.shape[0]} valores")
            
            st.info("📋 Columnas de X: " + ", ".join(X.columns))
            
            # ============================================
            # 4. ESTANDARIZACIÓN
            # ============================================
            st.markdown('<div class="sub-header">📏 PASO 4: Estandarización con StandardScaler</div>', unsafe_allow_html=True)
            
            st.caption("Método: StandardScaler (media=0, desviación estándar=1)")
            
            with st.expander("📊 Estadísticas ANTES de estandarizar"):
                st.dataframe(X.describe())
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
            
            with st.expander("📊 Estadísticas DESPUÉS de estandarizar"):
                st.dataframe(X_scaled_df.describe())
            
            st.success("✅ Estandarización completada exitosamente")
            
            # ============================================
            # 5. DIVISIÓN TRAIN/TEST
            # ============================================
            st.markdown('<div class="sub-header">🎯 PASO 5: División Entrenamiento/Prueba (70/30)</div>', unsafe_allow_html=True)
            
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled_df, y,
                test_size=0.3,
                random_state=42,
                stratify=y  # Mantener proporción de clases
            )
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### 🎓 Conjunto de Entrenamiento (70%)")
                st.metric("X_train", f"{X_train.shape[0]} × {X_train.shape[1]}")
                st.metric("y_train", f"{y_train.shape[0]} valores")
                
                st.write("**Distribución de clases:**")
                train_dist = y_train.value_counts().sort_index()
                for idx, count in train_dist.items():
                    st.write(f"• {iris.target_names[idx]}: {count}")
            
            with col2:
                st.markdown("##### 🧪 Conjunto de Prueba (30%)")
                st.metric("X_test", f"{X_test.shape[0]} × {X_test.shape[1]}")
                st.metric("y_test", f"{y_test.shape[0]} valores")
                
                st.write("**Distribución de clases:**")
                test_dist = y_test.value_counts().sort_index()
                for idx, count in test_dist.items():
                    st.write(f"• {iris.target_names[idx]}: {count}")
            
            st.success("✅ División estratificada mantiene la proporción de clases")
            
            # ============================================
            # 6. VISUALIZACIÓN
            # ============================================
            st.markdown('<div class="sub-header">📊 PASO 6: Visualización</div>', unsafe_allow_html=True)
            
            fig, ax = plt.subplots(figsize=(10, 7))
            
            # Scatter plot: sepal length vs petal length
            for i, nombre in enumerate(iris.target_names):
                mask = y_train == i
                ax.scatter(
                    X_train.loc[mask, 'sepal length (cm)'],
                    X_train.loc[mask, 'petal length (cm)'],
                    label=nombre,
                    alpha=0.7,
                    s=100,
                    edgecolors='black',
                    linewidth=0.5
                )
            
            ax.set_xlabel('Sepal Length (estandarizado)', fontsize=12)
            ax.set_ylabel('Petal Length (estandarizado)', fontsize=12)
            ax.set_title('Distribución de Iris: Sepal Length vs Petal Length\n(Datos Estandarizados)', 
                        fontsize=14, fontweight='bold')
            ax.legend(title='Especie', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            plt.close()
            
            st.success("✅ Las clases muestran una separación clara en el espacio de características")
            
            # ============================================
            # SALIDA ESPERADA
            # ============================================
            st.markdown('<div class="sub-header">📋 SALIDA ESPERADA</div>', unsafe_allow_html=True)
            
            st.markdown("##### ✅ Primeros 5 registros del conjunto de ENTRENAMIENTO:")
            train_sample = pd.concat([X_train.head(5).reset_index(drop=True), 
                                     y_train.head(5).reset_index(drop=True)], axis=1)
            train_sample['target_name'] = train_sample['target'].map(lambda x: iris.target_names[x])
            st.dataframe(train_sample, use_container_width=True)
            
            st.markdown("##### ✅ Resumen de dimensiones:")
            resultado_df = pd.DataFrame({
                'Conjunto': ['Entrenamiento', 'Prueba', 'Total'],
                'X shape': [f"{X_train.shape[0]} × {X_train.shape[1]}", 
                          f"{X_test.shape[0]} × {X_test.shape[1]}",
                          f"{len(df)} × {X.shape[1]}"],
                'y shape': [str(y_train.shape[0]), str(y_test.shape[0]), str(len(df))],
                'Porcentaje': ['70%', '30%', '100%']
            })
            st.dataframe(resultado_df, use_container_width=True)
            
            # Mensaje de éxito final
            st.markdown('<div class="success-message">🎉 <b>PROCESAMIENTO COMPLETADO EXITOSAMENTE</b><br>El dataset Iris está listo para entrenar modelos de clasificación de Machine Learning.</div>', unsafe_allow_html=True)
            
            # Descargar datos procesados
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.download_button(
                    label="📥 X_train.csv",
                    data=X_train.to_csv(index=False),
                    file_name="iris_X_train.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col2:
                st.download_button(
                    label="📥 X_test.csv",
                    data=X_test.to_csv(index=False),
                    file_name="iris_X_test.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col3:
                st.download_button(
                    label="📥 y_train.csv",
                    data=y_train.to_csv(index=False, header=['target']),
                    file_name="iris_y_train.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col4:
                st.download_button(
                    label="📥 y_test.csv",
                    data=y_test.to_csv(index=False, header=['target']),
                    file_name="iris_y_test.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
        except Exception as e:
            st.error(f"❌ Error durante el procesamiento: {str(e)}")
            st.exception(e)
    
    else:
        st.info("👆 Haz clic en el botón '▶️ Ejecutar Procesamiento Completo' para iniciar el análisis del dataset Iris.")
        
        # Mostrar información del dataset
        st.markdown("### 🌸 Acerca del Dataset Iris")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Información General:**
            - 📊 150 muestras (50 por clase)
            - 🔢 4 características numéricas
            - 🎯 3 clases (especies de flores)
            - ✅ Sin valores nulos
            - ⚖️ Dataset balanceado
            """)
        
        with col2:
            st.markdown("""
            **Características:**
            - Sepal length (cm)
            - Sepal width (cm)
            - Petal length (cm)
            - Petal width (cm)
            
            **Clases:**
            - Setosa
            - Versicolor
            - Virginica
            """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 📖 Recursos")
st.sidebar.markdown("""
- [Pandas Docs](https://pandas.pydata.org/)
- [Scikit-learn Docs](https://scikit-learn.org/)
- [Streamlit Docs](https://docs.streamlit.io/)
- [Iris Dataset Info](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset)
""")