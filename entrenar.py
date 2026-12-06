import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Cargar y limpiar el dataset
datos = pd.read_csv("sensores_planta.csv")
datos = datos.dropna()

# Separar variables de entrada y salida
X = datos.drop(columns=["estado"])
y = datos["estado"]

# Dividir los datos: 80% entrenamiento y 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Crear el modelo Random Forest
modelo = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Entrenar el modelo
modelo.fit(X_train, y_train)

# Evaluar la precision
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)

print("========================================")
print("ORION MAINTENANCE IA")
print("========================================")
print(f"Registros totales: {len(datos)}")
print(f"Registros de entrenamiento: {len(X_train)}")
print(f"Registros de prueba: {len(X_test)}")
print(f"Accuracy: {precision * 100:.2f}%")

# Verificar precision minima
if precision >= 0.80:
    print("Modelo aprobado.")
else:
    print("El modelo necesita mejoras.")

# Guardar el modelo entrenado
joblib.dump(modelo, "modelo_mantenimiento.pkl")

print("Modelo exportado correctamente.")
print("========================================")