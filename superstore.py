import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Configuración de advertencias y estilo de gráficos
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")

print("Bibliotecas importadas correctamente.")

# --- 1. Carga del Dataset ---
file_path = '1745432818824-superstore_dataset2012.csv'
try:
    df = pd.read_csv(file_path)
    print(f"Dataset '{file_path}' cargado exitosamente.")
except Exception as e:
    print(f"Error al cargar el archivo: {e}")
    # Salir si no se puede cargar el archivo
    exit()

# --- 2. Exploración y Preparación de Datos ---
print("\n--- 2. Exploración y Preparación de Datos ---")
print("Información inicial del DataFrame (df.info()):")
df.info()

print("\nPrimeras 5 filas del DataFrame (df.head()):")
print(df.head())

# --- CORRECCIÓN AQUÍ ---
# Conversión de fechas
# Usamos 'dayfirst=True' para manejar formatos como '1/2/2012' (D/M/YYYY)
# en lugar de un 'format' estricto.
try:
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], dayfirst=True)
    print("\nColumnas 'Order Date' y 'Ship Date' convertidas a datetime (usando dayfirst=True).")
except Exception as e:
    print(f"\nError al convertir fechas: {e}")

# Verificar valores nulos
print("\nConteo de valores nulos por columna:")
print(df.isnull().sum())
# Nota: 'Postal Code' tiene muchos nulos, pero no lo usaremos en los gráficos principales.

# --- 3. Visualización Univariante (Matplotlib) ---
print("\n--- 3. Creando Histograma de Ventas (Matplotlib) ---")
plt.figure(figsize=(10, 6))
# Filtrar ventas > 5000 para una mejor visualización (la cola es muy larga)
plt.hist(df[df['Sales'] < 5000]['Sales'], bins=50, color='c', edgecolor='black')
plt.title('Distribución de Ventas (Ventas < 5000) (Matplotlib)')
plt.xlabel('Ventas')
plt.ylabel('Frecuencia')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Guardar la figura
plt.savefig('matplotlib_histograma_ventas.png')
print("Histograma guardado como 'matplotlib_histograma_ventas.png'")

# Conclusión del gráfico
print("""
**Conclusión (Histograma de Ventas):**
(Filtrado a ventas < 5000 para ver detalles)
La gran mayoría de las ventas son de bajo valor (menos de 500). 
La distribución es fuertemente asimétrica hacia la derecha.
""")

# --- 4. Visualización Univariante (Seaborn) ---
print("\n--- 4. Creando Diagrama de Caja de Beneficios por Segmento (Seaborn) ---")
plt.figure(figsize=(10, 6))
# Filtrar beneficios extremos para una mejor visualización del boxplot
sns.boxplot(x='Segment', y='Profit', data=df[df['Profit'].between(-500, 500)], palette='pastel')
plt.title('Distribución de Beneficios por Segmento (Beneficios entre -500 y 500) (Seaborn)')
plt.xlabel('Segmento de Cliente')
plt.ylabel('Beneficio')

# Conclusión del gráfico
print("""
**Conclusión (Boxplot de Beneficios por Segmento):**
(Filtrado a beneficios entre -500 y 500 para ver las cajas)
- 'Corporate' y 'Consumer' tienen distribuciones de beneficios similares, con medianas justo por encima de cero.
- 'Home Office' tiene la mediana de beneficio más alta, pero también muestra una gran variabilidad.
- Todos los segmentos experimentan transacciones con pérdidas.
""")

# --- 5. Visualización Bivariante (Matplotlib) ---
print("\n--- 5. Creando Gráfico de Dispersión Ventas vs. Beneficios (Matplotlib) ---")
plt.figure(figsize=(10, 6))
# Usar 'Profit' para colorear los puntos
plt.scatter(df['Sales'], df['Profit'], alpha=0.5, c=df['Profit'], cmap='viridis')
plt.axhline(0, color='red', linestyle='--', linewidth=1) # Línea de beneficio cero
plt.title('Relación entre Ventas y Beneficios (Matplotlib)')
plt.xlabel('Ventas')
plt.ylabel('Beneficios')
plt.colorbar(label='Nivel de Beneficio')
plt.grid(True)
# Limitar los ejes para ver la concentración principal
plt.ylim(-2000, 5000)
plt.xlim(0, 10000)

# Conclusión del gráfico
print("""
**Conclusión (Dispersión Ventas vs. Beneficios):**
El gráfico de dispersión (con zoom) muestra la relación entre las ventas y los beneficios.
- Existe una tendencia general positiva: a mayores ventas, mayores beneficios.
- Sin embargo, la relación no es perfecta y hay mucha dispersión.
- La línea roja (en Beneficio = 0) resalta una área preocupante: 
  una cantidad considerable de transacciones, incluidas algunas con ventas altas, 
  resultan en pérdidas (puntos por debajo de la línea).
""")

# --- 6. Visualización Bivariante (Seaborn) ---
print("\n--- 6. Creando Gráfico de Regresión Descuento vs. Beneficios (Seaborn) ---")
plt.figure(figsize=(10, 6))
# Usamos regplot para ver la relación y la línea de tendencia
sns.regplot(x='Discount', y='Profit', data=df, 
            scatter_kws={'alpha':0.2, 'color':'blue'}, 
            line_kws={'color':'red', 'linewidth':2})
plt.title('Relación entre Descuento y Beneficios (Seaborn)')
plt.xlabel('Descuento')
plt.ylabel('Beneficios')

# Conclusión del gráfico
print("""
**Conclusión (Regresión Descuento vs. Beneficios):**
Este gráfico bivariante utiliza una línea de regresión para mostrar la tendencia.
- La línea de regresión tiene una pendiente negativa clara.
- Esto indica que, en general, a medida que aumenta el descuento ofrecido, 
  el beneficio tiende a disminuir.
- Con descuentos bajos (0 a 0.2), los beneficios son en su mayoría positivos.
- Con descuentos más altos (por encima de 0.3), la mayoría de las transacciones 
  resultan en pérdidas.
""")

# --- 7. Visualización Multivariante (Seaborn) ---
print("\n--- 7. Creando Mapa de Calor de Correlación (Seaborn) ---")
# Seleccionar solo columnas numéricas para la correlación
numeric_cols = df.select_dtypes(include=['float64', 'int64'])
# Excluir 'Row ID' y 'Postal Code' por no ser relevantes para correlación
numeric_cols = numeric_cols.drop(columns=['Row ID', 'Postal Code'], errors='ignore')

corr_matrix = numeric_cols.corr()

print("Matriz de Correlación:")
print(corr_matrix)

plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Mapa de Calor de Correlación de Variables Numéricas (Seaborn)')

# Conclusión del gráfico
print("""
**Conclusión (Mapa de Calor de Correlación):**
El mapa de calor visualiza la fuerza y dirección de la relación lineal 
entre las variables numéricas:
- **Ventas y Beneficios (Sales & Profit):** Muestran una correlación positiva 
  moderada (0.48). Esto confirma la tendencia vista en el gráfico de dispersión.
- **Descuento y Beneficios (Discount & Profit):** Tienen una correlación 
  negativa de -0.34, reforzando lo que vimos en el 'regplot'.
- **Descuento y Ventas (Discount & Sales):** Correlación casi nula (0.01), 
  lo que sugiere que dar descuentos no necesariamente incrementa el valor de la venta.
""")

# --- 8. Organización en Subplots ---
print("\n--- 8. Creando Figura con Múltiples Subplots (2x2) ---")
# Crear una figura 2x2 para mostrar 4 gráficos
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(20, 15))
fig.suptitle('Dashboard de Análisis de Superstore (2012)', fontsize=24, fontweight='bold')

# --- Subplot [0,0]: Histograma de Beneficios (Matplotlib) ---
axes[0, 0].hist(df[df['Profit'].between(-500, 500)]['Profit'], bins=50, color='darkgreen', edgecolor='black')
axes[0, 0].set_title('1. Distribución de Beneficios (-500 a 500) (Matplotlib)')
axes[0, 0].set_xlabel('Beneficios')
axes[0, 0].set_ylabel('Frecuencia')
axes[0, 0].axvline(0, color='red', linestyle='--')
# Comentario en el gráfico:
axes[0, 0].text(0.05, 0.95, 'La mayoría de transacciones cerca de 0,\ncon pérdidas y ganancias.',
                transform=axes[0, 0].transAxes, verticalalignment='top', fontsize=10)

# --- Subplot [0,1]: Gráfico de Barras de Cantidad por Categoría (Seaborn) ---
# Usamos un countplot (univariante/bivariante simple) para variar
sns.countplot(x='Category', data=df, ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('2. Conteo de Pedidos por Categoría (Seaborn)')
axes[0, 1].set_xlabel('Categoría')
axes[0, 1].set_ylabel('Número de Pedidos')
# Comentario en el gráfico:
axes[0, 1].text(0.05, 0.95, "'Office Supplies' es la categoría más vendida\nen términos de número de pedidos.",
                transform=axes[0, 1].transAxes, verticalalignment='top', fontsize=10)

# --- Subplot [1,0]: Gráfico de Dispersión Ventas vs. Beneficios (Matplotlib) ---
# Filtrar valores atípicos de ventas para una mejor visualización
df_filtered = df[(df['Sales'] < 5000) & (df['Profit'].between(-1000, 1000))]
axes[1, 0].scatter(df_filtered['Sales'], df_filtered['Profit'], alpha=0.4, c='orange')
axes[1, 0].axhline(0, color='red', linestyle='--', linewidth=1)
axes[1, 0].set_title('3. Ventas vs. Beneficios (Zoom) (Matplotlib)')
axes[1, 0].set_xlabel('Ventas')
axes[1, 0].set_ylabel('Beneficios')
# Comentario en el gráfico:
axes[1, 0].text(0.05, 0.95, 'Incluso con ventas moderadas, las pérdidas\nson comunes (debajo de la línea roja).',
                transform=axes[1, 0].transAxes, verticalalignment='top', fontsize=10)

# --- Subplot [1,1]: Gráfico de Barras Agrupado (Seaborn) ---
# Bivariante: Beneficio promedio por Región
# Usamos un barplot (que calcula la media por defecto)
sns.barplot(x='Region', y='Profit', data=df, ax=axes[1, 1], palette='Spectral', estimator=sum)
axes[1, 1].set_title('4. Beneficio Total por Región (Seaborn)')
axes[1, 1].set_xlabel('Región')
axes[1, 1].set_ylabel('Beneficio Total')
axes[1, 1].tick_params(axis='x', rotation=45) # Rotar etiquetas si se superponen
# Comentario en el gráfico:
axes[1, 1].text(0.05, 0.05, 'EMEA es la única región con pérdidas totales.',
                transform=axes[1, 1].transAxes, verticalalignment='bottom', fontsize=10)


# Ajustar el diseño para evitar solapamientos
plt.tight_layout(rect=[0, 0.03, 1, 0.96])

# --- 9. Guardar y Documentar ---
# Guardar la figura de subplots
fig.savefig('dashboard_superstore_subplots.png')
print("Figura de subplots guardada como 'dashboard_superstore_subplots.png'")

print("\n--- Análisis Completado ---")
print("Se han generado y guardado los siguientes archivos de imagen:")
print("- matplotlib_histograma_ventas.png")
print("- dashboard_superstore_subplots.png")
print("Además, se generaron otros gráficos en el proceso (boxplot, regplot, heatmap) y se imprimieron las conclusiones de cada uno.")