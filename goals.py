"""Strategic candidate generation and a trace of the terms actually used in selection."""
import chess
from outcomes import Coordinator
from counterfactual import Preference
import numpy as np
from planner import Planner
from world import World, describe, SIZES, EXPERTS, LABELS, HORIZONS

OWNER = np.repeat(np.arange(6), SIZES)
RISK = len(LABELS)-SIZES[-1]

def tendencies(board):
    """Estimate recent checking, capture and quiet move rates, reset on a new history."""
    history = board.copy(stack=40)
    counts = np.array([1.,3.,6.])
    while history.move_stack:
        move = history.pop()
        if history.turn != board.turn:
            counts[0 if history.gives_check(move) else 1 if history.is_capture(move) else 2] += 1
    return counts/counts.sum()

def follow(board, moves):
    b=board.copy(stack=False)
    for m in moves:
        b.push(m)
    return b

class Goals:
    def __init__(self, world, strategy):
        self.outcomes=Coordinator()
        self.world=world
        self.strategy=strategy
        self.reset()

    def reset(self):
        self.anchor=None
        self.intent=None
        self.expiry=0
        self.trace=[]
        self.evidence={}

    def label(self,i):
        if not self.board.turn:
            if i==9:return 'establish a knight on d4'
            if i==15:return 'put a rook on the second rank'
        return LABELS[i]

    def begin(self,b,pref):
        self.trace=[]
        self.evidence={}
        self.offsets={}
        self.board=b
        self.pref=pref
        self.current,self.forecast,self.gate=self.world.predict(b)
        self.profile=tendencies(b)
        # Explicit adjustments to learned event rates, not a second learned policy.
        adjusted,self.effects,impact=self.outcomes.route(b,self.current,self.forecast,self.gate)
        adjusted[2]*=1+2*(self.profile[0]-.1)
        adjusted[3]*=1+(self.profile[1]-.3)
        adjusted[4]*=1+(.3-self.profile[1])
        adjusted/=adjusted.sum()
        self.routing=adjusted
        score=(self.forecast.T@np.array([.55,.30,.15]))*(1-self.current)
        self.priority=score*impact*np.sqrt(6*adjusted[OWNER])
        self.priority[RISK:]=0
        if self.intent is not None:
            prev=b.copy(stack=1)
            reply=prev.pop() if prev.move_stack else None
            reason=None
            if reply is None or self.anchor!=prev.fen():reason='different position history'
            elif self.current[self.intent]:reason='goal achieved'
            elif b.is_check():reason='king in check'
            elif b.ply()>=self.expiry:reason='planning window ended'
            elif self.priority[self.intent]<.12:reason='forecast no longer supports goal'
            if reason:
                self.trace.append(f'Released {self.label(self.intent)} ({reason})')
                self.intent=None
            else:
                self.priority[self.intent]+=.20
        self.targets=[int(i) for i in np.argsort(-self.priority)[:6] if self.priority[i]>.08]

    def proposals(self):
        # Direct transformations plus intermediate moves on routes to d5 or open files.
        ranked=[]
        for m in self.pref:
            child=follow(self.board,[m])
            state=describe(child,self.board.turn)
            gain=float(state@self.priority)
            piece=self.board.piece_type_at(m.from_square)
            d5=chess.D5 if self.board.turn else chess.D4
            if piece==chess.KNIGHT and d5 in child.attacks(m.to_square):
                gain+=.6*self.priority[9]
            if piece==chess.PAWN:
                gain+=.4*self.priority[chess.square_file(m.from_square)]
            if gain>0:ranked.append((gain,self.pref[m],m.uci(),m))
        return [x[-1] for x in sorted(ranked,reverse=True)[:3]]

    def alignment(self,board,variations,scores,previous):
        forecast,bonuses=self.strategy.alignment(board,variations,scores,previous)
        best=max(scores.values())
        for move,entry in variations.items():
            pv=entry['pv'][:9]
            loss=best-scores[move]
            if loss>85 or not self.targets:continue
            node=board.copy(stack=False)
            progress={}
            danger=0.
            for j,step in enumerate(pv):
                node.push(step)
                if j%2==0 and j+1<len(pv):continue
                state=describe(node,board.turn)
                for target in self.targets:
                    if state[target]:
                        progress.setdefault(target,j+1)
                danger=max(danger,float((state[RISK:]*(1-self.current[RISK:])).sum()))
            # Prefer a transformation that is still present at the end of the line.
            if not progress:continue
            def weight(i):
                return self.priority[i]*(.94**(progress[i]-1))*(1 if state[i] else .25)
            target=max(progress,key=weight)
            penalty=min(.65,danger*self.routing[5])
            bonus=float(np.clip((weight(target)-penalty)*(1-loss/85),-.6,.8))
            bonuses[move]+=bonus
            self.evidence[move]=(target,bonus,loss,pv,progress[target],bool(state[target]))
        if getattr(self,'preference',None) is not None:
            self.offsets=self.preference.adjust(board,variations,scores)
            for m,delta in self.offsets.items():
                bonuses[m]+=delta
        return forecast,bonuses

    def record(self,chosen,scores):
        if chosen in self.offsets:
            self.trace.append(f'Paired self-play adjustment {self.offsets[chosen]:+.3f} logits vs search leader')
        self.trace.append('Routing '+' '.join(f'{label}={p:.2f}' for label,p in zip(EXPERTS,self.routing)))
        if chosen not in self.evidence or self.evidence[chosen][1]<=0:
            self.intent=None
            self.trace.append('No supported goal for this choice. No active commitment.')
            return
        i,bonus,loss,pv,step,durable=self.evidence[chosen]
        if self.intent!=i:self.expiry=self.board.ply()+20
        self.intent=i
        self.anchor=follow(self.board,[chosen]).fen()
        predictions=' '.join(f'{h}m={v:.0%}' for h,v in zip(HORIZONS,self.forecast[:,i]))
        self.trace.extend([
            f'{EXPERTS[OWNER[i]]} goal {self.label(i)} | forecast {predictions}',
            f'Outcome association {self.effects[i]:+.3f} score units | conditional training estimate',
            f'Observed at ply +{step} | persists at line end {durable} | plan bonus {bonus:+.3f} logits | search gap {loss} cp',
            'Candidate line '+' '.join(m.uci() for m in pv),
            f'Reconsider on check, completion, loss of support, search gap over 85 cp or ply {self.expiry}.'
        ])

class Probe:
    def __init__(self,engine,extra):
        self.engine,self.extra=engine,extra

    def analyse(self,board,limit,**kw):
        # The scout sets a three-line cap. Extend only the full candidate search.
        roots=kw.get('root_moves')
        if roots and kw.get('multipv')==len(roots):
            roots=list(dict.fromkeys([*roots,*self.extra]))
            kw.update(root_moves=roots,multipv=len(roots))
        return self.engine.analyse(board,limit,**kw)

class TraceSampler:
    """Measure the direct effect of goal bonuses holding the searched moves fixed."""
    def __init__(self,rng,goals):
        self.rng,self.goals=rng,goals
        self.note=None

    def choices(self,moves,weights):
        chosen=self.rng.choices(moves,weights)[0]
        index=moves.index(chosen)
        adjusted=np.array(weights,dtype=float)
        bonuses=np.array([self.goals.evidence[m][1] if m in self.goals.evidence else 0 for m in moves])
        bonuses=bonuses+np.array([self.goals.offsets.get(m,0.) for m in moves])
        reference=adjusted*np.exp(-bonuses)
        self.note=(f'Choice {chosen.uci()} on same shortlist | without goal bonuses '
                   f'{reference[index]/reference.sum():.1%} | with bonuses {adjusted[index]/adjusted.sum():.1%}')
        return [chosen]

class GoalPlanner(Planner):
    def __init__(self,strategy,value):
        self.goals=Goals(World(),strategy)
        super().__init__(self.goals,value)

    def reset(self):
        super().reset()
        self.goals.reset()

    def select(self,engine,board,rating,pref,fit,biases,rng):
        self.goals.begin(board,pref)
        probe=Probe(engine,self.goals.proposals())
        sampler=TraceSampler(rng,self.goals)
        chosen,scores=super().select(probe,board,rating,pref,fit,biases,sampler)
        if sampler.note:self.goals.trace.append(sampler.note)
        if scores:self.goals.record(chosen,scores)
        return chosen,scores


class PairedPlanner(GoalPlanner):
    def __init__(self,strategy,value):
        super().__init__(strategy,value)
        self.goals.preference=Preference()
