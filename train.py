import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree
import pickle

# ======================
# DATASET
# ======================
data = pd.DataFrame({
    'edad': [22,25,28,30,32,35,38,40,42,45,48,50,52,55,58,60],
    'ingresos': [1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000,7500,8000,8500,9000],
    'deuda': [200,400,600,800,1000,1500,2000,2500,2800,3000,3200,3500,3800,4000,4200,4500],
    'riesgo': [0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1]
})

X = data[['edad','ingresos','deuda']]
y = data['riesgo']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

modelo = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    random_state=42
)

modelo.fit(X_train, y_train)

# ======================
# MÉTRICAS
# ======================
y_pred = modelo.predict(X_test)
print("Precisión:", accuracy_score(y_test, y_pred))

# ======================
# IMPORTANCIA
# ======================
plt.figure()
plt.title("Importancia de Variables")
plt.bar(X.columns, modelo.feature_importances_)
plt.savefig("importancia.png")

# ======================
# VISUALIZAR UN ÁRBOL
# ======================
plt.figure(figsize=(12,8))
plot_tree(modelo.estimators_[0], feature_names=X.columns, filled=True)
plt.savefig("arbol.png")

# ======================
# GUARDAR MODELO
# ======================
with open("modelo.pkl", "wb") as f:
    pickle.dump(modelo, f)

print("Modelo listo")