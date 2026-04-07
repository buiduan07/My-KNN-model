from sklearn import datasets
from knn import KNN
from utils import train_test_split, accuracy
import matplotlib.pyplot as plt

iris=datasets.load_iris()
X,y=iris.data, iris.target

X_train,X_test,y_train,y_test =train_test_split(X,y,test_size=0.2)

clf=KNN(k=5)
clf.fit(X_train, y_train)
predictions=clf.predict(X_test)

acc=accuracy(y_test, predictions)
print(f"KNN Accuracy: {acc*100:.2f}%")

plt.scatter(X_test[:, 0], X_test[:, 1], c=predictions, cmap='viridis', edgecolors='k')
plt.title(f"KNN Classification (k=5) - Accuracy: {acc*100:.2f}%")
plt.show()