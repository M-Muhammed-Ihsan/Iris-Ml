import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
mydata = pd.read_csv("iris.csv")
X = mydata[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
le = LabelEncoder()
y = le.fit_transform(mydata["Species"])
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred)*100,2))
getSepalLengthCm = float(input("Enter SepalLengthCm: "))
getSepalWidthCm = float(input("Enter SepalWidthCm: "))
getPetalLengthCm = float(input("Enter PetalLengthCm: "))
getPetalWidthCm = float(input("Enter PetalWidthCm: "))
encoded_prediction = model.predict([[getSepalLengthCm, getSepalWidthCm, getPetalLengthCm, getPetalWidthCm]])[0]
predicted_species = le.inverse_transform([encoded_prediction])
print("Predicted Species:", predicted_species[0])