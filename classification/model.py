import numpy as np

data=np.genfromtxt(fname="candy-data.csv",delimiter=",",skip_header=1)
rng = np.random.default_rng()

#shuffling the data and using characteristics to predict win/loss
rng.shuffle(data)
Y=(data[:, -1]>50).astype(float)
X=data[:, 1:10]

#using k-fold cross validation due to small dataset size and dividing into 5 folds
fold_size=X.shape[0]//5
X_fold,Y_fold=[],[]
for i in range(5):
  X_fold.append(X[i*fold_size:(i+1)*fold_size,:])
  Y_fold.append(Y[i*fold_size:(i+1)*fold_size])

def train_test(i,X_fold,Y_fold):
  X_test=X_fold[i]
  Y_test=Y_fold[i]
  X_train,Y_train=[],[]
  for j in range(5):
    if i!=j:
      X_train.append(X_fold[j])
      Y_train.append(Y_fold[j])
  X_train=np.concatenate(X_train,axis=0)
  Y_train=np.concatenate(Y_train,axis=0)
  return X_train,X_test,Y_train,Y_test

#assigning random values to weights
def initialize(dim):
  w1 = np.random.rand(dim)
  w0 = np.random.rand()
  return w1, w0

def sigmoid(z):
    return 1/(1+np.exp(-z))

def predict_y(X,w1,w0):
  if len(w1)==1:
    w1=w1[0]
    return sigmoid(X*w1+w0)
  return sigmoid(np.dot(X,w1)+w0)

def compute_cost(Y, y_hat):
    m = len(Y)
    epsilon = 1e-15
    y_hat = np.clip(y_hat, epsilon, 1 - epsilon)
    return -(1/m)*np.sum(Y*np.log(y_hat)+(1-Y)*np.log(1-y_hat))

def update_parameters(X,Y,y_hat,w0,w1,learning_rate):
  m = len(Y)
  db=(np.sum(y_hat-Y))/m
  dw=np.dot(y_hat-Y,X)/m
  w0_new=w0-learning_rate*db
  w1_new=w1-learning_rate*dw
  return w0_new,w1_new

def run_gradient_descent(X,Y,alpha,max_iterations,stopping_threshold = 1e-6):
  dims = 1
  if len(X.shape)>1:
    dims = X.shape[1]
  w1,w0=initialize(dims)
  previous_cost = None
  cost_history = np.zeros(max_iterations)
  for itr in range(max_iterations):
    y_hat=predict_y(X,w1,w0)
    cost=compute_cost(Y,y_hat)
    if previous_cost and abs(previous_cost-cost)<=stopping_threshold:
      break
    cost_history[itr]=cost
    previous_cost = cost
    old_w1=w1
    old_w0=w0
    w0,w1=update_parameters(X,Y,y_hat,old_w0,old_w1,alpha)
  return w0,w1,cost_history


def cross_validation(X_fold,Y_fold):
  learning_rate=0.001
  iterations=5000
  acc_train_l,acc_test_l=[],[]
  for i in range(5):
    X_train,X_test,Y_train,Y_test=train_test(i,X_fold,Y_fold)
    w0, w1, cost_history = run_gradient_descent(X_train, Y_train, learning_rate, iterations)
    acc_train=np.mean((predict_y(X_train, w1, w0) > 0.5).astype(float)==Y_train)
    acc_test=np.mean((predict_y(X_test,w1,w0)>0.5).astype(float)==Y_test)
    acc_train_l.append(acc_train)
    acc_test_l.append(acc_test)
  print("Training accuracy: ",np.mean(acc_train_l),"\nTesting accuracy: ",np.mean(acc_test_l))

cross_validation(X_fold,Y_fold)

