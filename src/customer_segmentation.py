import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("../data/ifood_df.csv")

print(df.isnull().sum())
print(df.duplicated().sum())

print("Before:", df.shape)

df = df.drop_duplicates()

print("After:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

features = [
    "Income",
    "Age",
    "MntTotal",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumCatalogPurchases"
]

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()
# K-Means Clustering

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print(df["Cluster"].value_counts())
plt.figure(figsize=(10,6))

sns.scatterplot(
    x="Income",
    y="MntTotal",
    hue="Cluster",
    data=df,
    palette="Set1"
)

plt.title("Customer Segments")

plt.xlabel("Income")
plt.ylabel("Total Spending")

plt.show()
print("\nCluster Summary:")

print(
    df.groupby("Cluster")[
        ["Income", "Age", "MntTotal"]
    ].mean()
)
import pickle

pickle.dump(kmeans, open("../model.pkl", "wb"))
pickle.dump(scaler, open("../scaler.pkl", "wb"))

print("Model Saved Successfully")