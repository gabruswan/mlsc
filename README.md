
# ============================================================
# EXPERIMENT 1: LINEAR REGRESSION
# Dataset: framingham.csv
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

df = pd.read_csv("framingham.csv")
df.fillna(df.median(numeric_only=True), inplace=True)

X = df[['age']]
y = df['heartRate']

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

print("MSE:", mean_squared_error(y, y_pred))

age = float(input("Enter age: "))
prediction = model.predict(pd.DataFrame({'age': [age]}))

print("Predicted Heart Rate:", prediction[0])

plt.scatter(X, y)
plt.plot(X, y_pred, color='red')
plt.xlabel("Age")
plt.ylabel("Heart Rate")
plt.show()


# ============================================================
# EXPERIMENT 2: DIMENSIONALITY REDUCTION (PCA, LDA, SVD)
# Dataset: WineQT.csv
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

df = pd.read_csv("WineQT.csv")
df.drop("Id", axis=1, inplace=True)

X = df.drop("quality", axis=1)
y = df["quality"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=2)
result = pca.fit_transform(X_scaled)

print("PCA Result:")
print(result[:5])

plt.scatter(result[:, 0], result[:, 1], c=y)
plt.title("PCA")
plt.show()

# LDA
lda = LinearDiscriminantAnalysis(n_components=2)
result = lda.fit_transform(X_scaled, y)

print("LDA Result:")
print(result[:5])

plt.scatter(result[:, 0], result[:, 1], c=y)
plt.title("LDA")
plt.show()

# SVD
svd = TruncatedSVD(n_components=2)
result = svd.fit_transform(X_scaled)

print("SVD Result:")
print(result[:5])

plt.scatter(result[:, 0], result[:, 1], c=y)
plt.title("SVD")
plt.show()


# ============================================================
# EXPERIMENT 3: RANDOM FOREST AND SVM
# Dataset: survey.csv
# ============================================================

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("survey.csv")

df = df.drop(columns=["Timestamp", "comments"])

df.replace("NA", pd.NA, inplace=True)

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

# Encoding
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# Split data
X = df.drop("treatment", axis=1)
y = df["treatment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))


# ============================================================
# EXPERIMENT 4: SELF ORGANIZING MAP (SOM)
# Dataset: CC.csv
# Install: pip install minisom
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("CC.csv")

ids = df["CUST_ID"]

df = df.drop("CUST_ID", axis=1)

df.fillna(df.mean(numeric_only=True), inplace=True)

scaler = MinMaxScaler()
X = scaler.fit_transform(df)

# Create SOM
som = MiniSom(
    10, 10, X.shape[1],
    sigma=1.0,
    learning_rate=0.5
)

# Train
som.random_weights_init(X)
som.train_random(X, 1000)

print("Training Completed")

# U-Matrix
plt.pcolor(som.distance_map())
plt.colorbar()
plt.title("SOM U-Matrix")
plt.show()

# Customer Mapping
for x in X:
    winner = som.winner(x)
    plt.plot(winner[0], winner[1], 'ro')

plt.title("Customer Mapping")
plt.show()

# Clustering
clusters = [som.winner(x) for x in X]

result = pd.DataFrame({
    "Customer_ID": ids,
    "Cluster": clusters
})

print(result.head())


# ============================================================
# EXPERIMENT 5: FUZZY SET OPERATIONS
# ============================================================

X = [10, 20, 30, 40, 50]

A = {
    10: 0.2,
    20: 0.5,
    30: 0.8,
    40: 1.0,
    50: 0.6
}

B = {
    10: 0.7,
    20: 0.4,
    30: 0.6,
    40: 0.3,
    50: 0.9
}

# Union
union = {x: max(A[x], B[x]) for x in X}
print("Union:", union)

# Intersection
intersection = {x: min(A[x], B[x]) for x in X}
print("Intersection:", intersection)

# Complement
complement = {x: 1-A[x] for x in X}
print("Complement:", complement)

# Difference
difference = {x: min(A[x], 1-B[x]) for x in X}
print("Difference:", difference)

# Support
support = [x for x in X if A[x] > 0]
print("Support:", support)

# Core
core = [x for x in X if A[x] == 1]
print("Core:", core)

# Height
height = max(A.values())
print("Height:", height)

# Alpha Cut
alpha = 0.5
alpha_cut = [x for x in X if A[x] >= alpha]
print("Alpha Cut:", alpha_cut)

# Strong Alpha Cut
strong = [x for x in X if A[x] > alpha]
print("Strong Alpha Cut:", strong)


# ============================================================
# EXPERIMENT 6: FUZZY RELATIONS
# ============================================================

X = ['x1', 'x2', 'x3']
Y = ['y1', 'y2', 'y3']

R = {
    ('x1','y1'): 0.2,
    ('x1','y2'): 0.8,
    ('x1','y3'): 0.5,

    ('x2','y1'): 0.6,
    ('x2','y2'): 0.4,
    ('x2','y3'): 0.9,

    ('x3','y1'): 0.3,
    ('x3','y2'): 0.7,
    ('x3','y3'): 0.1
}

print("Fuzzy Relation:", R)

# Projection on X
PX = {}

for x in X:
    PX[x] = max(R[(x,y)] for y in Y)

print("Projection on X:", PX)

# Projection on Y
PY = {}

for y in Y:
    PY[y] = max(R[(x,y)] for x in X)

print("Projection on Y:", PY)

# Cylindrical Extension
CE = {}

for x in X:
    for y in Y:
        CE[(x,y)] = PX[x]

print("Cylindrical Extension:", CE)


# ============================================================
# EXPERIMENT 7: NEWTON'S OPTIMIZATION METHOD
# Function: f(x) = x^2 - 4x + 4
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# Function
def f(x):
    return x**2 - 4*x + 4

# First derivative
def df(x):
    return 2*x - 4

# Second derivative
def d2f(x):
    return 2

# Initial guess
x = 10

# Newton's Method
for i in range(10):

    x_new = x - df(x)/d2f(x)

    print("Iteration:", i+1, "x:", x_new)

    if abs(x_new-x) < 0.000001:
        x = x_new
        break

    x = x_new

print("Optimal x:", x)
print("Minimum value:", f(x))

# Plot
X = np.linspace(-2, 12, 100)

plt.plot(X, f(X))
plt.scatter(x, f(x), color='red')
plt.title("Newton's Optimization")
plt.grid()
plt.show()


# ============================================================
# EXPERIMENT 8: GENETIC ALGORITHM WITH NEURAL NETWORK
# ============================================================

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Create Dataset
X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=8,
    n_classes=2,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Neural Network
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def predict(X, w1, w2):
    hidden = sigmoid(X @ w1)
    output = sigmoid(hidden @ w2)
    return (output.ravel() > 0.5).astype(int)

# Initialize Population
population = [
    (np.random.randn(10, 5), np.random.randn(5, 1))
    for _ in range(20)
]

# Genetic Algorithm
for generation in range(50):

    fitness = []

    for w1, w2 in population:
        pred = predict(X_train, w1, w2)
        fitness.append(accuracy_score(y_train, pred))

    # Selection
    best = np.argsort(fitness)[-10:]
    parents = [population[i] for i in best]

    # Crossover and Mutation
    new_population = parents.copy()

    while len(new_population) < 20:

        p1, p2 = np.random.choice(10, 2, replace=False)

        w1 = (parents[p1][0] + parents[p2][0]) / 2
        w2 = (parents[p1][1] + parents[p2][1]) / 2

        # Mutation
        w1 += np.random.randn(10, 5) * 0.01
        w2 += np.random.randn(5, 1) * 0.01

        new_population.append((w1, w2))

    population = new_population

# Evaluation
fitness = [
    accuracy_score(y_train, predict(X_train, w1, w2))
    for w1, w2 in population
]

best = np.argmax(fitness)

w1, w2 = population[best]

pred = predict(X_test, w1, w2)

print("Final Accuracy:", accuracy_score(y_test, pred))
