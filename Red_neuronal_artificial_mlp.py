# red mpl . pip install numpy matplotlib tensorflow==2.17 oracledb .
import oracledb
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# conexion oracle
def get_connection():
    dsn = oracledb.makedsn("localhost", 1521, service_name="orcl")
    return oracledb.connect(user="system", password="Tapiero123", dsn=dsn)

def generar_datos(n=1000):
    x= np.linspace(-5, 5, n)
    y= np.sin(x) * (x**2)
    return x, y

# modelo de red neuronal
def crear_modelo():
    model = tf.keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(1,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    return model

# entrenamiento
x, y = generar_datos()

x_train = x.reshape(-1, 1)
y_train = y.reshape(-1, 1)

model = crear_modelo()
model.fit(x_train, y_train, epochs=100, verbose=1)

# prediccion + derivada (autograd)
def calcular_derivada(model, x_vals):
    x_tf = tf.convert_to_tensor(x_vals.reshape(-1, 1), dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x_tf)
        y_pred = model(x_tf)

    dy_dx = tape.gradient(y_pred, x_tf)
    return y_pred.numpy().flatten(), dy_dx.numpy().flatten()

# integral metodo del trapecio
def calcular_integral(x, y_pred):
    integral = np.cumsum((y_pred[:-1] + y_pred[1:]) / 2 * np.diff(x))
    integral = np.insert(integral, 0 , 0) # mismo tamano .
    return integral

# guardar en oracle 
def guardar_en_oracle(x, y_real, y_pred, derivada, integral):
    conn = get_connection()
    cursor = conn.cursor()

    sql = """
    INSERT INTO RESULTADOS_RNA (X, Y_REAL, Y_PRED, DERIVADA, INTEGRAL)
    VALUES (:1, :2, :3, :4, :5)
    """

    data = [
    (float(a), float(b), float(c), float(d), float(e))
    for a, b, c, d, e in zip(x, y_real, y_pred, derivada, integral)
]

    cursor.executemany(sql, data)
    conn.commit()

    cursor.close()
    conn.close()

# ejecucion completa
# DATOS
x, y_real = generar_datos()

# prediccion + derivada
y_pred, derivada = calcular_derivada(model, x)

# integral
integral = calcular_integral(x, y_pred)

# guardar en oracle .
guardar_en_oracle(x, y_real, y_pred, derivada, integral)

print("proceso completado .")


