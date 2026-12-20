"""Learn associations between newly realized strategic goals and final score."""
from pathlib import Path
import numpy as np
from world import World, SIZES, LABELS, encode, sigmoid

def context(x):
    """Interact each goal with phase, material balance and king pressure."""
    return np.stack([np.ones_like(x[...,0]),(x[...,21]-4)/4,
        np.tanh(2*x[...,0]),np.tanh(x[...,14]/2)],axis=-1)

def fit():
    data=np.load('examples.npz')
    x=data['x'].astype(float)
    state=data['current']
    y=data['score']
    valid=data['valid']
    ids,groups=np.unique(data['game'],return_inverse=True)
    split=data['game']%10
    train,val,test=split<8,split==8,split==9
    print('Games, positions',[(len(np.unique(groups[m])),m.sum()) for m in (train,val,test)])
    # Control for rating disparity, board, and the original coordinator representation.
    p=World().params
    z=(x-p['mean'])/p['scale']
    hidden=np.maximum(0,z@p['w6']+p['b6'])
    controls=np.column_stack([np.ones(len(y)),data['gap']/200,z,hidden])
    forecasts=[]
    for i,n in enumerate(SIZES):
        h=np.maximum(0,z@p[f'w{i}']+p[f'b{i}'])
        forecasts.append(sigmoid(h@p[f'v{i}']+p[f'c{i}']).reshape(-1,3,n))
    expected=np.concatenate(forecasts,axis=2)
    # Center transformations around the forecasts. Ignore horizons past game end.
    weights=valid*np.array([1,.60,.30])
    weights/=weights.sum(1,keepdims=True)
    surprise=np.sum((data['y']-expected)*weights[:,:,None],axis=1)*(1-state)
    a=(surprise[:,:,None]*context(x)[:,None,:]).reshape(len(y),-1)
    # Each game has equal total weight, including short games.
    row_weight=1/np.bincount(groups)[groups]
    row_weight/=row_weight[train].mean()
    def solve(design,ridge):
        left=design[train].T*row_weight[train]
        return np.linalg.solve(left@design[train]+np.diag(ridge),left@y[train])
    reg=np.full(controls.shape[1],75.)
    reg[0]=.01
    base=np.clip(controls@solve(controls,reg),0,1)
    design=np.column_stack([controls,a])
    def error(mask,pred):
        return float(np.average((pred[mask]-y[mask])**2,weights=row_weight[mask]))
    trials=[]
    for penalty in (20,80,320,1280):
        params=solve(design,np.r_[reg,np.full(a.shape[1],penalty)])
        pred=np.clip(design@params,0,1)
        trials.append((error(val,pred),penalty,params,pred))
    loss,penalty,params,pred=min(trials,key=lambda t:t[0])
    print('Validation penalty and loss',penalty,loss)
    print('Test score MSE controls only vs controls plus observed future events',error(test,base),error(test,pred))
    coeff=params[controls.shape[1]:].reshape(len(LABELS),-1)
    np.savez_compressed('outcome.npz',coeff=coeff,labels=LABELS)
    for name,row in zip(LABELS,coeff):print(name,round(row[0],4))

class Coordinator:
    def __init__(self):
        with np.load(Path(__file__).with_name('outcome.npz'),allow_pickle=False) as data:
            self.coeff=data['coeff']
            if tuple(data['labels'])!=LABELS or self.coeff.shape!=(32,4) or not np.isfinite(self.coeff).all():
                raise ValueError('Invalid outcome weights')

    def route(self,board,state,forecast,gate):
        effects=self.coeff@context(encode(board,state))
        # Skeptic tracks risks to prevent, not goals to seek.
        utility=np.clip(effects,-.15,.15)
        utility[-SIZES[-1]:]*=-1
        reach=(1-state)*(forecast.T@np.array([.55,.30,.15]))
        family=[]
        for indices in np.split(np.arange(len(state)),np.cumsum(SIZES)[:-1]):
            family.append((utility[indices]@reach[indices])/(.15+reach[indices].sum()))
        routed=gate*np.exp(5*np.array(family))
        return routed/routed.sum(),effects,np.exp(4*utility)

if __name__=='__main__':fit()
