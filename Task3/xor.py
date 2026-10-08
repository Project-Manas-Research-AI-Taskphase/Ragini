import numpy as np

X=np.array([[0,0],[0,1],[1,0],[1,1]])
Y=np.array([[0],[1],[1],[0]])

rng=np.random.default_rng(0)
w1=rng.standard_normal((2,2))
b1=np.zeros((2,))
w2=rng.standard_normal((2,1))
b2=np.zeros((1,))

def sigmoid(z):
    return 1/(1+np.exp(-z))

def forward(X,w1,b1,w2,b2):
    a=sigmoid(np.dot(X,w1)+b1)
    y_hat=sigmoid(np.dot(a,w2)+b2)
    return a, y_hat

def compute_loss(Y,y_hat):
    return np.mean((y_hat-Y)**2)/2

def backward(X,Y,y_hat,a,w2):
    dyhat=(y_hat-Y)/len(X)
    dz2=dyhat*y_hat*(1-y_hat)
    dw2=np.dot(np.transpose(a),dz2)
    db2=np.sum(dz2,axis=0)
    da=np.dot(dz2,np.transpose(w2))
    dz1=da*a*(1-a)
    dw1=np.dot(np.transpose(X),dz1)
    db1=np.sum(dz1,axis=0)
    return dw1, db1, dw2, db2

def grad_check(X,Y,w1,b1,w2,b2,eps=1e-5):
    a,y_hat=forward(X,w1,b1,w2,b2)
    analytic=backward(X,Y,y_hat,a,w2)
    params=[w1,b1,w2,b2]
    worst=0
    for p, g in zip(params, analytic):
        for idx in np.ndindex(p.shape):
            old=p[idx]
            p[idx]=old+eps
            L_plus=compute_loss(Y,forward(X,w1,b1,w2,b2)[1])
            p[idx]=old-eps
            L_minus=compute_loss(Y,forward(X,w1,b1,w2,b2)[1])
            p[idx]=old
            numerical=(L_plus-L_minus)/(2*eps)
            worst=max(worst,abs(numerical-g[idx]))
    return worst

print(grad_check(X,Y,w1,b1,w2,b2))

lr=0.5
for epoch in range(20000):
    a,y_hat=forward(X,w1,b1,w2,b2)
    dw1,db1,dw2,db2=backward(X,Y,y_hat,a,w2)
    w1-=lr*dw1
    b1-=lr*db1
    w2-=lr*dw2
    b2-=lr*db2
    if epoch%2000==0:
        print("Epoch:",epoch,"Loss:",compute_loss(Y, y_hat))
_,y_hat=forward(X,w1,b1,w2,b2)
print(np.round(y_hat, 3))

import matplotlib.pyplot as plt
xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
_, out = forward(grid, w1, b1, w2, b2)
out = out.reshape(xx.shape)
plt.contourf(xx, yy, out, levels=50, cmap="RdBu")
plt.colorbar(label="network output")
plt.contour(xx, yy, out, levels=[0.5], colors="k")
plt.scatter(X[:,0], X[:,1], c=Y.ravel(), cmap="RdBu", edgecolors="k", s=120)
plt.savefig("xor_boundary.png", bbox_inches="tight", dpi=300)
plt.show()

'''Output
1.4378333593190185e-12
Epoch: 0 Loss: 0.1256998576655749
Epoch: 2000 Loss: 0.12498283738214766
Epoch: 4000 Loss: 0.12484469211154996
Epoch: 6000 Loss: 0.11564559209900434
Epoch: 8000 Loss: 0.007233412638695795
Epoch: 10000 Loss: 0.002253164190788587
Epoch: 12000 Loss: 0.0012736821673321338
Epoch: 14000 Loss: 0.0008753473307136513
Epoch: 16000 Loss: 0.0006625625119969929
Epoch: 18000 Loss: 0.0005311269707704245
[[0.03 ]
 [0.972]
 [0.966]
 [0.027]]
'''