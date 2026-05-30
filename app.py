from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import os

app = Flask(__name__)

# =========================
# LOAD DATASET
# =========================

data = pd.read_csv('iris.csv')

# =========================
# ENCODE SPECIES
# =========================

encoder = LabelEncoder()

data['species'] = encoder.fit_transform(data['species'])

# =========================
# FEATURES AND TARGET
# =========================

X = data.drop('species', axis=1)
y = data['species']

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# SCALING
# =========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# MODEL TRAINING
# =========================

model = LogisticRegression()

model.fit(X_train, y_train)

# =========================
# ACCURACY
# =========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# =========================
# CREATE GRAPH
# =========================

if not os.path.exists('static'):
    os.makedirs('static')

plt.figure(figsize=(8,6))

plt.scatter(
    data['petal_length'],
    data['petal_width'],
    c=data['species']
)

plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.title('Iris Flower Graph')

plt.savefig('static/graph.png')

plt.close()

# =========================
# HOME PAGE
# =========================

@app.route('/')

def home():

    return render_template(
        'index.html',
        accuracy=round(accuracy * 100,2)
    )

# =========================
# PREDICTION
# =========================

@app.route('/predict', methods=['POST'])

def predict():

    sepal_length = float(request.form['sepal_length'])
    sepal_width = float(request.form['sepal_width'])
    petal_length = float(request.form['petal_length'])
    petal_width = float(request.form['petal_width'])

    values = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    values = scaler.transform(values)

    prediction = model.predict(values)

    result = encoder.inverse_transform(prediction)

    return render_template(
        'index.html',
        prediction_text=result[0],
        accuracy=round(accuracy * 100,2)
    )

# =========================
# RUN APP
# =========================

if __name__ == '__main__':
    app.run(debug=True)