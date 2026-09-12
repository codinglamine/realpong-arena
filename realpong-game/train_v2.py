"""train_v2.py -- retrain on the NEW physics (accelerating ball + paddle-kick; bf now has an
8-step lag and is BEATABLE). Goal: WIN bigger vs the new bf. Fine-tunes the current agent,
KL-anchored to it, and PROMOTES to the submission only if it beats the current net score vs bf."""
import os
from collections import deque
import numpy as np, torch, torch.nn as nn
from arena import PongSym, TrackerAgent, RandomAgent, UP, DOWN, PADDLE_H, SIZE, BALL_VY_MAX, play_game
from newfolder import Net, features, Agent

HERE=os.path.dirname(os.path.abspath(__file__))
INIT=os.path.join(HERE,"newfolder_newphys_baseline.pt")   # current dominant agent (init + KL anchor)
SAVE=os.path.join(HERE,"newfolder_v2.pt")
BEST=os.path.join(HERE,"newfolder_trained_best.pt")       # submission (replace only if better)
ROLLOUT,EPOCHS,MB,CLIP=2560,4,256,0.2
LR,GAMMA,LAM,ENT,VCO,GC=2e-4,0.99,0.95,0.01,0.5,0.5
KL=float(os.environ.get("KL_COEF","0.02"))
TRACK,HIT,ANGLE=0.05,0.05,float(os.environ.get("ANGLE_COEF","0.15"))
PTS=21; EVAL_EVERY=int(os.environ.get("EVAL_EVERY","3")); MAXIT=int(os.environ.get("ITERS","0")) or None

class Weak:
    def __init__(s,n,sd): s.t=TrackerAgent(); s.n=n; s.rng=np.random.default_rng(sd)
    def reset(s): s.t.reset()
    def act(s,f):
        if s.n and s.rng.random()<s.n: return int(s.rng.choice([UP,DOWN]))
        return s.t.act(f)

def shape(env,hit,bvy):
    s=0.0
    if env.bvx>0:
        pc=env.pad_r+PADDLE_H/2.0; s+=TRACK*max(-1.,min(1.,1.-abs(pc-env.by)/(SIZE/2.)))
    if hit:
        oc=env.pad_l+PADDLE_H/2.0
        away=1.0 if ((env.bvy>0 and oc<SIZE/2) or (env.bvy<0 and oc>=SIZE/2)) else 0.3
        s+=HIT+ANGLE*(abs(bvy)/BALL_VY_MAX)*away
    return s

def play(net,opp,seed,rng,buf,anc):
    env=PongSym(seed=seed,points=PTS); obs=env.reset(seed=seed); prev=None
    while True:
        cur=obs["right"].ravel().astype(np.float32); x=features(cur,prev); prev=cur
        with torch.no_grad():
            p,v=net(torch.from_numpy(x).unsqueeze(0)); ap,_=anc(torch.from_numpy(x).unsqueeze(0))
        p=float(p.item()); v=float(v.item()); up=rng.random()<p; a=UP if up else DOWN
        lp=np.log(p+1e-8) if up else np.log(1-p+1e-8)
        obs,rew,done,info=env.step(a,opp.act(obs["left"]))
        hit=bool(info["hit_r"]); bvy=abs(env.bvy) if hit else 0.0
        r=rew["right"]+shape(env,hit,bvy)
        buf["x"].append(x); buf["a"].append(1. if up else 0.); buf["lp"].append(lp)
        buf["v"].append(v); buf["r"].append(r); buf["d"].append(1. if done else 0.); buf["ac"].append(float(ap.item()))
        if done: return env.score_r, env.score_l

def gae(r,v,d):
    n=len(r); adv=np.zeros(n,np.float32); g=0.
    for t in reversed(range(n)):
        nt=1.-d[t]; nv=v[t+1] if t+1<n else 0.; delta=r[t]+GAMMA*nv*nt-v[t]; g=delta+GAMMA*LAM*nt*g; adv[t]=g
    return adv, adv+np.asarray(v,np.float32)

def update(net,opt,buf,adv,ret):
    X=torch.tensor(np.asarray(buf["x"]),dtype=torch.float32); A=torch.tensor(buf["a"],dtype=torch.float32)
    OLD=torch.tensor(buf["lp"],dtype=torch.float32); AC=torch.tensor(buf["ac"],dtype=torch.float32)
    ADV=torch.tensor(adv); ADV=(ADV-ADV.mean())/(ADV.std()+1e-8); RET=torch.tensor(ret)
    n=len(X); idx=np.arange(n)
    for _ in range(EPOCHS):
        np.random.shuffle(idx)
        for s in range(0,n,MB):
            mb=torch.from_numpy(idx[s:s+MB]); p,v=net(X[mb])
            dist=torch.distributions.Bernoulli(probs=p.clamp(1e-6,1-1e-6))
            ratio=(dist.log_prob(A[mb])-OLD[mb]).exp()
            s1=ratio*ADV[mb]; s2=ratio.clamp(1-CLIP,1+CLIP)*ADV[mb]
            ad=torch.distributions.Bernoulli(probs=AC[mb].clamp(1e-6,1-1e-6))
            kl=torch.distributions.kl_divergence(dist,ad).mean()
            loss=-torch.min(s1,s2).mean()+VCO*(v-RET[mb]).pow(2).mean()-ENT*dist.entropy().mean()+KL*kl
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),GC); opt.step()

def net_vs_bf(path,games=6):
    ag=Agent(path); f=a=0
    for i in range(games):
        ag.reset(); sr,sl=play_game(ag,TrackerAgent(),seed=5000+i); f+=sr; a+=sl
    return f-a, f, a   # net, scored, conceded

def main():
    torch.manual_seed(0); rng=np.random.default_rng(0)
    anc=Net(); anc.load_state_dict(torch.load(INIT,map_location="cpu",weights_only=False)["model"]); anc.eval()
    net=Net(); src=SAVE if os.path.exists(SAVE) else INIT
    net.load_state_dict(torch.load(src,map_location="cpu",weights_only=False)["model"])
    opt=torch.optim.Adam(net.parameters(),lr=LR)
    base_net,bf,ba=net_vs_bf(INIT,6)
    best_net=base_net
    print(f"NEW-PHYSICS retrain | init={os.path.basename(src)} | baseline current agent vs NEW bf: {bf}-{ba} (net {base_net}) | beat this to promote\n")
    opps=[("bf",lambda s:TrackerAgent()),("bf",lambda s:TrackerAgent()),("bf",lambda s:TrackerAgent()),
          ("weak.3",lambda s:Weak(0.3,s)),("random",lambda s:RandomAgent(s))]
    wins50=deque(maxlen=50); net50=deque(maxlen=50); gi=it=0
    while MAXIT is None or it<MAXIT:
        buf={k:[] for k in ("x","a","lp","v","r","d","ac")}
        while len(buf["r"])<ROLLOUT:
            name,mk=opps[int(rng.integers(len(opps)))]; opp=mk(int(rng.integers(1<<30))); opp.reset()
            sr,sl=play(net,opp,int(rng.integers(1<<30)),rng,buf,anc); gi+=1
            won=sr>sl; wins50.append(1 if won else 0); net50.append(sr-sl)
            wr=np.mean(wins50)*100; nm=np.mean(net50); bw=int(wr/100*20); bar="#"*bw+"."*(20-bw)
            print(f"g {gi:5d} | {name:7s} | {sr:2d}-{sl:2d} {'W' if won else 'L'} | net {sr-sl:+3d} | win50 {wr:5.1f}% [{bar}] | netavg {nm:+4.1f}",flush=True)
        adv,ret=gae(buf["r"],buf["v"],buf["d"]); update(net,opt,buf,adv,ret); it+=1
        torch.save({"model":net.state_dict()},SAVE)
        if it%EVAL_EVERY==0:
            nnet,nf,na=net_vs_bf(SAVE,6); promo=""
            if nnet>best_net: best_net=nnet; torch.save({"model":net.state_dict()},BEST); promo="  ** PROMOTED (beats baseline vs bf)"
            print(f"\n  == iter {it} | vs NEW bf: {nf}-{na} (net {nnet}, best {best_net}, baseline {base_net}){promo} ==\n",flush=True)

if __name__=="__main__": main()
