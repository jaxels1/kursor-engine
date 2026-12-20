"""Represent counterfactual plans using only information available at search time."""
from pathlib import Path
import numpy as np
from world import describe, LABELS

def plan(board,pv):
    b=board.copy(stack=False)
    initial=describe(b,b.turn)
    states=[]
    for step,move in enumerate(pv[:6],1):
        b.push(move)
        if step%2==0 or step==min(6,len(pv)):
            states.append(describe(b,board.turn)-initial)
    return np.mean(states,axis=0)*.45+states[-1]*.55

class Preference:
    def __init__(self):
        with np.load(Path(__file__).with_name('preference.npz'),allow_pickle=False) as data:
            self.weights=data['weights']
            if tuple(data['labels'])!=LABELS or self.weights.shape!=(len(LABELS),) or not np.isfinite(self.weights).all():
                raise ValueError('Invalid plan preference checkpoint')

    def adjust(self,board,variations,scores):
        best=max(scores.values())
        # Avoid preferring a tactically refuted plan. Center on the best search line.
        quality={m:float(plan(board,e['pv'])@self.weights) for m,e in variations.items()
                 if best-scores[m]<=100}
        reference=quality[max(scores,key=scores.get)]
        return {m:float(np.clip(3*(q-reference),-.6,.6)*(1-(best-scores[m])/100))
                for m,q in quality.items()}
