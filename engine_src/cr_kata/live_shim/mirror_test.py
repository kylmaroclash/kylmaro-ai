"""Simulated battle A = "live", battle B = mirror fed only through the add-on. python mirror_test.py SRC [seeds] [mode]"""
import sys, pathlib, random, ctypes as C
S=pathlib.Path(sys.argv[1]); sys.path.insert(0,str(S/'runtime'))
import crsim_v4_min as M, numpy as np
I=C.c_int32; V=C.c_void_p
class U(C.Structure): _fields_=[(k,I) for k in "id side row x y hp sh dep di".split()]
class T(C.Structure): _fields_=[(k,I) for k in "side king x hp".split()]
e=M.CrSimV4Engine(S/'weights/enhanced_actor.npz'); L=e.lib
def fn(n,*a):
    f=getattr(L,'crsim_v2_kata_'+n); f.restype=I; f.argtypes=a; return f
tick=fn('tick',V); play=fn('play',V,*[I]*6); priv=fn('private',V,I,I,V,V,V,I); sync=fn('sync',V,V,I,V,I,V,V); step=fn('step',V,I); read=fn('read',V,V,I); ended=fn('ended',V)
mode=sys.argv[3] if len(sys.argv)>3 else 'all'
def board(b):
    a=(I*(8*256))(); n=read(b.ptr,a,256); return [tuple(a[8*i:8*i+8]) for i in range(n)]
inv=e.vocab['name_to_v2_card']
for seed in range(int(sys.argv[2]) if len(sys.argv)>2 else 5):
    R=random.Random(seed); gap=[]; tot=[0]*4
    with M.CrSimV4Battle(e) as A, M.CrSimV4Battle(e) as B:
        da,db=e.deck_from_names(M.HOG),e.deck_from_names(M.BAIT)
        A.init_paired_deck(seed,da,db); B.init_paired_deck(seed,da,e.deck_from_names("Knight Archer Giant Musketeer Minions Cannon Fireball Zap".split()))
        link={}; opp=[]
        for t in range(0,3600,5):
            if ended(A.ptr) or ended(B.ptr): break
            for s in (0,1):
                w,o,f=A.extract_obs_v4_public(s); fl=int(w[176]); cells=np.unpackbits(w[104:176].view('u1'),bitorder='little').reshape(4,576)
                k=[i for i in range(4) if fl>>i&1 and cells[i].any()]
                if k and R.random()<.08:
                    i=R.choice(k); c=int(R.choice(np.flatnonzero(cells[i]))); A.submit_action(s,i+1,c)
                    if s==0: B.submit_action(0,i+1,c)
            A.step(5)
            if step(B.ptr,5): print('step stopped',t,ended(B.ptr)); break
            rows=board(A); us=[]; tw=[]; awake=(I*2)(0,0)
            for (i,s,r,x,y,h,m,fl) in rows:
                if fl&1: tw.append(T(s,int(y<4000 or y>28000),x,int(1e6*max(0,h)/m)))
                else: us.append(U(link.get(i,-1),s,r,x,y,int(1e6*h/m) if m else -1,-1,-1,-1))
            ids=[r[0] for r in rows if not r[7]&1]
            out=(I*5)(); ua=(U*max(1,len(us)))(*us)
            if mode!='nosync': sync(B.ptr,ua,len(us),(T*max(1,len(tw)))(*tw),len(tw),awake,out)
            link={i:ua[j].id for j,i in enumerate(ids) if ua[j].id>0}
            for j in range(4): tot[j]+=out[j]
            gap.append(out[4])
            try: B.extract_obs_v4_public(0)
            except OSError as x: print('CRASH seed',seed,'tick',tick(B.ptr),x,'sync',list(out),'live rows',[(r[1],r[2]) for r in rows if not r[7]&1]); raise SystemExit(1)
    print('seed',seed,'end tick',t,'linked/added/removed/failed',tot,'gap avg/max',sum(gap)//max(1,len(gap)),max(gap))
