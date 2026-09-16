import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

df=pd.read_csv("pulsar_data_train.csv")
X=df.iloc[:, :-1]
Y=df.iloc[:, -1]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=42)
median=X_train.median()
X_train=X_train.fillna(median)
X_test=X_test.fillna(median)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

model=SVC(kernel='linear')
model.fit(X_train,Y_train)
Y_pred=model.predict(X_test)

cm=confusion_matrix(Y_test,Y_pred)
print("Confusion Matrix for linear kernel")
print("\t Predicted 0 Predicted 1")
print("Actual 0",cm[0][0],"\t  ",cm[0][1])
print("Actual 1",cm[1][0],"\t  ",cm[1][1])
precision=cm[1][1]/(cm[1][1]+cm[0][1])
recall=cm[1][1]/(cm[1][1]+cm[1][0])
f1=2*precision*recall/(precision+recall)
print("Precision: ",precision)
print("Recall: ",recall)
print("F1 Score: ",f1)

model=SVC(kernel='rbf')
model.fit(X_train,Y_train)
Y_pred=model.predict(X_test)

cm=confusion_matrix(Y_test,Y_pred)
print("Confusion Matrix for RBF kernel")
print("\t Predicted 0 Predicted 1")
print("Actual 0",cm[0][0],"\t  ",cm[0][1])
print("Actual 1",cm[1][0],"\t  ",cm[1][1])
precision=cm[1][1]/(cm[1][1]+cm[0][1])
recall=cm[1][1]/(cm[1][1]+cm[1][0])
f1=2*precision*recall/(precision+recall)
print("Precision: ",precision)
print("Recall: ",recall)
print("F1 Score: ",f1)

'''
The evaluation results for the RBF kernel were slightly better than the linear kernel.
Recall was higher but precision was lower indicating that the RBF kernel predicted less false negatives.

Linear results
Precision:  0.9725274725274725
Recall:  0.7797356828193832
F1 Score:  0.865525672371638

RBF results
Precision:  0.9631578947368421
Recall:  0.8061674008810573
F1 Score:  0.8776978417266188
'''