import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

df=pd.read_csv("gene_expression.csv")
X=df.iloc[:, :-1]
Y=df.iloc[:, -1]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

model=SVC(kernel='linear')
model.fit(X_train,Y_train)
Y_pred=model.predict(X_test)

cm=confusion_matrix(Y_test,Y_pred)
print("Confusion Matrix for linear kernel")
print("\t Predicted 0 Predicted 1")
print("Actual 0",cm[0][0],"\t    ",cm[0][1])
print("Actual 1",cm[1][0],"\t    ",cm[1][1])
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
print("Actual 0",cm[0][0],"\t    ",cm[0][1])
print("Actual 1",cm[1][0],"\t    ",cm[1][1])
precision=cm[1][1]/(cm[1][1]+cm[0][1])
recall=cm[1][1]/(cm[1][1]+cm[1][0])
f1=2*precision*recall/(precision+recall)
print("Precision: ",precision)
print("Recall: ",recall)
print("F1 Score: ",f1)

'''
The evaluation results for the RBF kernel were better overall than the linear kernel. 
This suggests there is a non linear relation between the data.

Linear results
Precision:  0.8146853146853147
Recall:  0.8566176470588235
F1 Score:  0.8351254480286738

RBF results
Precision:  0.947565543071161
Recall:  0.9301470588235294
F1 Score:  0.9387755102040817
'''