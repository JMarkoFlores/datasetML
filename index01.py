import streamlit as st
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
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
    ["🏠 Inicio", "🚢 Ejercicio 01: Titanic", "📊 Ejercicio 02: Próximamente", "🔬 Ejercicio 03: Próximamente"]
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
        st.markdown("### 🚢 Ejercicio 01")
        st.info("**Dataset del Titanic**\n\nPredicción de supervivencia de pasajeros")
        # if st.button("Ir al Ejercicio 01", use_container_width=True):
        #     st.rerun()
    
    with col2:
        st.markdown("### 📊 Ejercicio 02")
        st.warning("**Próximamente**\n\nEn desarrollo...")
        # st.button("Ir al Ejercicio 02", disabled=True, use_container_width=True)
    
    with col3:
        st.markdown("### 🔬 Ejercicio 03")
        st.warning("**Próximamente**\n\nEn desarrollo...")
        # st.button("Ir al Ejercicio 03", disabled=True, use_container_width=True)
    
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
            st.markdown('<div class="sub-header">🔧 PASO 3: Imputación de Valores Nulos</div>', unsafe_allow_html=True)
            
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
            dataset = pd.read_csv("/mnt/user-data/uploads/Titanic_dataset.csv")
            st.markdown("### 👀 Vista previa del dataset")
            st.dataframe(dataset.head(), use_container_width=True)
        except:
            st.warning("⚠️ No se pudo cargar la vista previa del dataset.")

# ============================================
# EJERCICIOS 02 Y 03
# ============================================
elif "Ejercicio 02" in ejercicio:
    st.markdown('<div class="main-header">📊 Ejercicio 02</div>', unsafe_allow_html=True)
    st.info("🚧 Este ejercicio estará disponible próximamente...")
    st.balloons()

elif "Ejercicio 03" in ejercicio:
    st.markdown('<div class="main-header">🔬 Ejercicio 03</div>', unsafe_allow_html=True)
    st.info("🚧 Este ejercicio estará disponible próximamente...")
    st.snow()

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 📖 Recursos")
st.sidebar.markdown("""
- [Pandas Docs](https://pandas.pydata.org/)
- [Scikit-learn Docs](https://scikit-learn.org/)
- [Streamlit Docs](https://docs.streamlit.io/)
""")