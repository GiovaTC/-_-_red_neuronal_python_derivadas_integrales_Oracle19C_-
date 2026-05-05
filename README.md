# -_-_red_neuronal_python_derivadas_integrales_Oracle19C_- :. 
🧠 Red Neuronal en Python + Derivadas + Integrales + Oracle 19c:

<img width="1254" height="1254" alt="image" src="https://github.com/user-attachments/assets/8cb05a1f-9eef-43df-a608-6a7b9465804b" />        

<img width="2552" height="1077" alt="image" src="https://github.com/user-attachments/assets/993a86ac-aa09-46e7-9247-93367daab9b2" />    

```
📌 Solucion completa:
Implementación de una red neuronal artificial (MLP) en Python para aproximar funciones matemáticas, calcular derivadas e integrales, y persistir resultados en Oracle 19c .

🧠 1. Enfoque del problema:

Se construye:

Red neuronal Feedforward (MLP) con TensorFlow/Keras
Entrenada para aproximar la función:
f(x)=sin(x).x2

Luego se calcula:

📈 Derivada → usando diferenciación automática
∫ Integral → usando integración numérica

Finalmente:

💾 Se almacenan resultados en Oracle 19c

🗄️ 2. Script Oracle 19c:
CREATE TABLE RESULTADOS_RNA (
    ID NUMBER GENERATED ALWAYS AS IDENTITY,
    X NUMBER,
    Y_REAL NUMBER,
    Y_PRED NUMBER,
    DERIVADA NUMBER,
    INTEGRAL NUMBER,
    FECHA TIMESTAMP DEFAULT SYSTIMESTAMP
);

🐍 3. Dependencias Python:
pip install tensorflow numpy matplotlib cx_Oracle

🔌 4. Conexión a Oracle:
import cx_Oracle

def get_connection():
    dsn = cx_Oracle.makedsn("localhost", 1521, service_name="ORCLPDB1")
    return cx_Oracle.connect(user="usuario", password="password", dsn=dsn)
    
📊 5. Generación de datos:
import numpy as np

def generar_datos(n=1000):
    x = np.linspace(-5, 5, n)
    y = np.sin(x) * (x**2)
    return x, y
    
🤖 6. Modelo de Red Neuronal:
import tensorflow as tf
from tensorflow.keras import layers

def crear_modelo():
    model = tf.keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(1,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    return model
    
🏋️ 7. Entrenamiento:
x, y = generar_datos()

x_train = x.reshape(-1, 1)
y_train = y.reshape(-1, 1)

model = crear_modelo()
model.fit(x_train, y_train, epochs=100, verbose=1)

📈 8. Predicción + Derivada (Autograd):
def calcular_derivada(model, x_vals):
    x_tf = tf.convert_to_tensor(x_vals.reshape(-1, 1), dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x_tf)
        y_pred = model(x_tf)

    dy_dx = tape.gradient(y_pred, x_tf)
    return y_pred.numpy().flatten(), dy_dx.numpy().flatten()
    
∫ 9. Integral (Método del Trapecio):
def calcular_integral(x, y_pred):
    integral = np.cumsum((y_pred[:-1] + y_pred[1:]) / 2 * np.diff(x))
    integral = np.insert(integral, 0, 0)  # mismo tamaño
    return integral
    
💾 10. Guardar en Oracle:
def guardar_en_oracle(x, y_real, y_pred, derivada, integral):
    conn = get_connection()
    cursor = conn.cursor()

    sql = """
    INSERT INTO RESULTADOS_RNA (X, Y_REAL, Y_PRED, DERIVADA, INTEGRAL)
    VALUES (:1, :2, :3, :4, :5)
    """

    data = list(zip(x, y_real, y_pred, derivada, integral))

    cursor.executemany(sql, data)
    conn.commit()

    cursor.close()
    conn.close()
    
🚀 11. Ejecucion completa:
# Datos
x, y_real = generar_datos()

# Predicción + derivada
y_pred, derivada = calcular_derivada(model, x)

# Integral
integral = calcular_integral(x, y_pred)

# Guardar en Oracle
guardar_en_oracle(x, y_real, y_pred, derivada, integral)

print("Proceso completado ✔")

📊 12. Visualización (Opcional):
import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))
plt.plot(x, y_real, label="Real")
plt.plot(x, y_pred, label="Predicción")
plt.legend()
plt.title("Aproximación con Red Neuronal")
plt.show()

🧩 Arquitectura
Python
 ├── NumPy (datos)
 ├── TensorFlow (RNA)
 ├── GradientTape (derivadas)
 ├── Integración numérica
 └── cx_Oracle (persistencia)
          ↓
     Oracle 19c
     
🔎 Posibles mejoras
Implementar Deep Learning (más capas ocultas)
Cambiar función objetivo:
Polinomios
Exponenciales
Persistir:
Pesos del modelo
Métricas de entrenamiento
Crear API REST:
Flask
FastAPI
Integrar visualización en dashboard interactivo :. . / .
