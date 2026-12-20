"""Observable strategic targets from the perspective of the player at the root."""
from pathlib import Path
import chess
import numpy as np
from value_net import features

EXPERTS = ('Architect','Predator','Fortress','Oracle','Trickster','Skeptic')
TARGETS = (
    tuple('open the '+f+'-file' for f in 'abcdefgh') + ('advance a queenside pawn','establish a knight on d5','create a passed pawn','occupy an open file'),
    ('attack the enemy king ring','pressure the queenside','pressure the kingside','put a rook on the seventh'),
    ('shelter the king','end enemy king pressure','eliminate loose pieces','hold both central files with pawns'),
    ('reach a queenless position','reach a minor-piece ending or simpler','activate the king','enter an ending ahead in material'),
    ('create contact on both wings','create a loose enemy piece','attack two enemy pieces','advance a central pawn'),
    ('face a loose piece','face pressure near our king','fall behind in material','allow an advanced enemy pawn')
)
SIZES = tuple(map(len,TARGETS))
LABELS = sum(TARGETS,())
WIDTH = len(LABELS)
HORIZONS = (5,10,20)
LEFT = chess.BB_FILES[0]|chess.BB_FILES[1]|chess.BB_FILES[2]
RIGHT = chess.flip_horizontal(LEFT)
CENTER = chess.BB_FILE_D|chess.BB_FILE_E
FAR = chess.BB_RANK_5|chess.BB_RANK_6|chess.BB_RANK_7
COST = (0,1,3,3,5,9,0)

def describe(board, us):
    b = board if us else board.mirror()
    ours, theirs = b.occupied_co[chess.WHITE], b.occupied_co[chess.BLACK]
    king, enemy = b.king(chess.WHITE), b.king(chess.BLACK)
    pawns = b.pawns & ours
    attacked = [0,0]
    material = 0
    for sq in chess.scan_forward(b.occupied):
        color = b.color_at(sq)
        attacked[color] |= b.attacks_mask(sq)
        material += (1 if color else -1)*COST[b.piece_type_at(sq)]
    danger, pressure = attacked
    loose = danger & ours & ~pressure & ~b.kings
    targets = pressure & theirs & ~b.kings
    open_files = [not (b.pawns & f) for f in chess.BB_FILES]
    passed = False
    for sq in chess.scan_forward(pawns):
        file = chess.BB_FILES[sq%8]
        corridor = file | chess.shift_right(file) | chess.shift_left(file)
        if not (corridor & (chess.BB_ALL << (8*(sq//8+1))) & b.pawns & theirs):
            passed = True
            break
    ring = chess.BB_KING_ATTACKS[king]
    threat = (ring & danger).bit_count() >= 2
    ending = (b.occupied & ~b.pawns & ~b.kings).bit_count()<=4
    return np.asarray([
        *open_files, bool(pawns & LEFT & FAR), bool(b.knights & ours & chess.BB_D5), passed,
        any(open_files[i] and b.rooks & ours & f for i,f in enumerate(chess.BB_FILES)),
        (pressure & chess.BB_KING_ATTACKS[enemy]).bit_count()>=2,
        (pressure & LEFT & FAR).bit_count()>=4,(pressure & RIGHT & FAR).bit_count()>=4,
        bool(b.rooks & ours & chess.BB_RANK_7),
        (pawns & ring).bit_count()>=2 and king//8==0 and king%8 in (0,1,2,6,7),
        not threat,not loose,bool(pawns & chess.BB_FILE_D) and bool(pawns & chess.BB_FILE_E),
        not b.queens, ending and not (b.rooks|b.queens),bool(chess.BB_SQUARES[king] & chess.BB_CENTER),
        ending and material>0,
        bool(targets & LEFT and targets & RIGHT),bool(targets & ~danger),targets.bit_count()>=2,
        bool(pawns & CENTER & FAR),
        bool(loose),threat,material<0,bool(b.pawns & theirs & (chess.BB_RANK_2|chess.BB_RANK_3))
    ],dtype=np.float32)

def encode(board, state):
    b = board if board.turn else board.mirror()
    ranks = []
    for c in (True,False):
        for file in chess.BB_FILES:
            mask = b.pawns & file & b.occupied_co[c]
            ranks.append((mask.bit_length()-1)//8 + 1 if mask else 0)
    return np.concatenate([features(board),state,np.asarray(ranks,dtype='f')])

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-25,25)))

class World:
    def __init__(self,path=None):
        with np.load(path or Path(__file__).with_name('world.npz'),allow_pickle=False) as data:
            if tuple(data['labels'])!=LABELS:
                raise ValueError('Incompatible goal schema')
            self.params = {k:data[k] for k in data.files if k!='labels'}

    def predict(self,board):
        p=self.params
        state=describe(board,board.turn)
        x=(encode(board,state)-p['mean'])/p['scale']
        def head(i):
            h=np.maximum(x@p[f'w{i}']+p[f'b{i}'],0)
            return h@p[f'v{i}']+p[f'c{i}']
        predictions=np.concatenate([sigmoid(head(i)).reshape(3,n) for i,n in enumerate(SIZES)],axis=1)
        gate=head(6)
        gate=np.exp(gate-gate.max())
        return state,predictions,gate/gate.sum()
