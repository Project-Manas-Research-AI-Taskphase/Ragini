import numpy as np

a=np.genfromtxt(fname="weatherHistory.csv",delimiter=",",skip_header=1)
rng=np.random.default_rng()

#shuffling the dataset and using humidity and wind speed to predict temperature
rng.shuffle(a)
Y1=a[:, 3]
X1=a[:, [5, 6]]

#scaling the data such their values relative to the standard deviation is same so that the same alpha can fit both
scaled_X=(X1-np.mean(X1, axis=0))/np.std(X1, axis=0)
X1=scaled_X

#splitting the dataset into training and testing
split_point = int(0.8 * X1.shape[0])
X, X_test=X1[:split_point,:], X1[split_point:,:]
Y, Y_test=Y1[:split_point], Y1[split_point:]

#considering random weights
def initialize(dim):
  w1 = np.random.rand(dim)
  w0 = np.random.rand()
  return w1, w0

def compute_cost(Y, y_hat):
    m = len(Y)
    cost = (1/(2*m)) * np.sum(np.square(y_hat - Y))
    return cost

def predict_y(X,w1,w0):
  if len(w1)==1:
    w1 = w1[0]
    return X*w1+w0
  return np.dot(X,w1)+w0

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

learning_rate = 0.001
iterations = 5000
w0,w1,cost_history = run_gradient_descent(X,Y,learning_rate,iterations)

test_predictions=predict_y(X_test,w1,w0)
test_cost=compute_cost(Y_test,test_predictions)

rmse=np.sqrt(2 * cost_history[-1])
test_rmse=np.sqrt(2*test_cost)

print("Train cost:", cost_history[-1], "Test cost:", test_cost)
print("Train RMSE:", rmse, "Test RMSE:", test_rmse)
