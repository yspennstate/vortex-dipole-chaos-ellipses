"""Figures and numerical illustrations."""
import numpy as np, matplotlib, time
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize
from scipy.integrate import solve_ivp
plt.rcParams.update({"mathtext.fontset":"cm","font.family":"serif","font.size":10,"pdf.fonttype":42,"axes.linewidth":.6})
t00=time.time()
class Tab:
    def __init__(s,b,n=20001):
        s.b=b; th=np.linspace(0,2*np.pi,n); sp=np.sqrt(np.sin(th)**2+b*b*np.cos(th)**2)
        a=np.concatenate([[0],np.cumsum((sp[1:]+sp[:-1])/2*np.diff(th))]); s.L=a[-1]; s.Q=s.L/4; s.th=th; s.x=a/s.Q
    def ang(s,x): 
        k=np.floor(np.asarray(x)/4); return np.interp(np.asarray(x)-4*k,s.x,s.th)+2*np.pi*k
    def par(s,t):
        k=np.floor(np.asarray(t)/(2*np.pi)); return np.interp(np.asarray(t)-2*np.pi*k,s.th,s.x)+4*k
    def r(s,x): t=s.ang(x); return np.array([np.cos(t),s.b*np.sin(t)])
    def T(s,x):
        t=s.ang(x); v=np.array([-np.sin(t),s.b*np.cos(t)]); return v/np.sqrt((v**2).sum(0))
    def step(s,x,p):
        r,T=s.r(x),s.T(x); v=p*T+np.sqrt(1-p*p)*np.array([-T[1],T[0]])
        D=np.array([1,1/s.b**2]); lam=-2*(r*v*D).sum()/(v*v*D).sum(); h=r+lam*v
        th=np.arctan2(h[1]/s.b,h[0])%(2*np.pi); sx=float(s.par(th)); c=float((v*s.T(sx)).sum())
        return sx, c, (sx+2-2*c/np.sqrt(1+c*c))%4
def save(f,n): f.savefig(n,bbox_inches="tight",pad_inches=.03); plt.close(f)
g=lambda u:2-np.sqrt(4-u*u)
# 1 stationarity of the action along F
tb=Tab(.5); x,p=.3,.21; seq=[]
for i in range(6):
    s,c,X=tb.step(x,p); seq.append((x,s,c,X,p)); x,p=X,c
def wrap(u): return (u+2)%4-2
err=0
for i in range(5):
    x,s,c,X,p=seq[i]; u=wrap(X-(s-2)); err=max(err,abs(u/np.sqrt(4-u*u)+c), abs(seq[i+1][4]-c))
    f=lambda a,bb:np.hypot(*(tb.r(a)-tb.r(bb)))/tb.Q
    e=1e-4; err=max(err,abs((f(x,s+e)-f(x,s-e))/(2*e)-c),abs(-(f(x+e,s)-f(x-e,s))/(2*e)-p))
print("action/billiard mismatch",err)
# 2 billiard orbit figure
def ell(ax,b,k=1,**kw): 
    t=np.linspace(0,2*np.pi,400); ax.plot(k*np.cos(t),k*b*np.sin(t),**kw)
f,ax=plt.subplots(figsize=(5,2.7)); ell(ax,.5,c="k",lw=1.1); x,p=.35,.12
for i in range(4):
    s,c,X=tb.step(x,p); a,bq=tb.r(x),tb.r(s); ax.annotate("",xy=a+.55*(bq-a),xytext=a,arrowprops=dict(arrowstyle="->",lw=.8)); ax.plot([a[0],bq[0]],[a[1],bq[1]],"k",lw=.8)
    k=1-.025*(i+1); xs=np.linspace(s,s+(X-s)%4,200); q=tb.r(xs); ax.plot(k*q[0],k*q[1],"k",lw=.5,ls=["-","--","-.",":"][i]); ax.plot(*bq,"ko",ms=3); ax.text(*(1.1*bq),str(i+1),ha="center",va="center"); x,p=X,c
ax.set_aspect("equal"); ax.axis("off"); save(f,"fig/orbit.pdf")
# 3 phase portraits
f,axs=plt.subplots(1,2,figsize=(6.3,2.9),sharey=True)
rng=np.random.default_rng(1)
for ax,b in zip(axs,(.5,.95)):
    T=Tab(b,6001); pts=[]
    for j in range(16):
        x,p=rng.uniform(0,4),rng.uniform(-.92,.92)
        for i in range(260): s,c,x=T.step(x,p); p=c; pts.append((x,p))
    pts=np.array(pts); ax.plot(pts[:,0],pts[:,1],"k.",ms=.9,mew=0); ax.set_xlim(0,4); ax.set_ylim(-1,1); ax.set_xlabel("$x$"); ax.set_title("$b=%s$"%b,fontsize=10)
axs[0].set_ylabel("$p$"); save(f,"fig/portrait.pdf")
# 4 minimal connection
n=7
def cost(z,T):
    xs=np.concatenate([[0]*1,z[:n],[2]]); ys=np.concatenate([[0],z[n:]]); 
    # chain x0=0,y0=0,x1..xn,y1..yn-?,2
    r1=T.r(xs[:-1]); r2=T.r(ys); A=(2-np.sqrt(((r1+r2)**2).sum(0)))/T.Q; return A.sum()+g(np.clip(xs[1:]-ys,-1.41,1.41)).sum()
best={}
for b in (.5,.7):
    T=Tab(b); vals=[]
    for c0 in np.linspace(3.5,4.5,5):
        z0=np.concatenate([2/(1+np.exp(-1.6*(np.arange(1,n+1)-c0))),2/(1+np.exp(-1.6*(np.arange(1,n+1)+.5-c0)))])
        R=minimize(cost,z0,args=(T,),method="L-BFGS-B",bounds=[(0,2)]*(2*n),options=dict(maxiter=250,ftol=1e-13)); vals.append((R.fun,R.x))
    vals.sort(key=lambda v:v[0]); best[b]=vals[0]; print("b",b,"min cost",vals[0][0],"range",vals[-1][0]); print(" x sites",np.round(vals[0][1][:n],4)," y",np.round(vals[0][1][n:],4))
T=Tab(.5); z=best[.5][1]; f,axs=plt.subplots(1,2,figsize=(6.3,2.5)); ax=axs[0]
ax.plot(range(1,n+1),z[:n],"ko",ms=4,label="$x_i$"); ax.plot(np.arange(1,n+1)+.5,z[n:],"k^",ms=4,mfc="w",label="$y_i$"); ax.set_xlabel("$i$"); ax.legend(frameon=False); ax.axhline(0,lw=.4,c="k"); ax.axhline(2,lw=.4,c="k")
ax=axs[1]; ell(ax,.5,c="k",lw=1)
for i in range(n): a,bq=T.r(z[i]),-T.r(z[n+i]); ax.plot([a[0],bq[0]],[a[1],bq[1]],"k",lw=.7)
ax.set_aspect("equal"); ax.axis("off"); save(f,"fig/connection.pdf")
# 5 obstruction inequality table: 2Q(1-b^2) - b d(1+2q^2)^1.5 at worst admissible theta
for b in (.3,.5,.75,.8,.85):
    T=Tab(b); th=np.linspace(.02,np.pi/2-1e-3,4000); d=np.sqrt(np.sin(th)**2+(b*np.cos(th))**2); q=b/np.tan(th); ok=2*q/np.sqrt(1+2*q*q)<T.par(th)
    print("b",b,"min margin",(2*T.Q*(1-b*b)-b*d*(1+2*q*q)**1.5)[ok].min())
# 6 wall layer in the half plane
c=.4; dl=np.concatenate([np.linspace(1e-3,8,1500)]); 
def yy(D):
    f=lambda y:1/(D*D+c*c)+1/(4*y*(y+c))-1; return brentq(f,1e-9,1e7)
D=dl[dl>np.sqrt(1-c*c)+.004]; y=np.array([yy(v) for v in D]); xW=y+c
rt=(xW**-1/2); rp=(y**-1/2); sW=np.concatenate([[0],np.cumsum((rt/(rt+rp))[:-1]*np.diff(D))]); sP=sW-D
f,ax=plt.subplots(figsize=(5.6,2.1)); ax.plot(sW,xW,"k",lw=1); ax.plot(sP,y,"k--",lw=1); ax.axhline(0,c="k",lw=1.4); ax.set_ylim(-.05,3); ax.axhline((np.sqrt(1+c*c)+c)/2,c="k",lw=.4,ls=":"); ax.axhline((np.sqrt(1+c*c)-c)/2,c="k",lw=.4,ls=":")
ax.text(sW[-1]*.8,1.05,"$W$"); ax.text(sP[-1]*.8,.55,"$P$"); ax.set_ylabel(r"$h/\sigma$"); ax.set_xticks([]); [ax.spines[k].set_visible(False) for k in ("top","right","bottom")]; save(f,"fig/layer.pdf")
# 7 genuine dipole against the billiard, domain f(z)=z+a z^2
a=.15; F=lambda z:z+a*z*z; F1=lambda z:1+2*a*z
def rhs(t,u):
    z,w=u[0]+1j*u[1],u[2]+1j*u[3]
    def G(z,w): return .5*(-2*z/(1-abs(z)**2)+np.conj(2*a/F1(z)))+w/(1-np.conj(z)*w)+1/np.conj(z-w)
    dz=1j*G(z,w)/abs(F1(z))**2; dw=-1j*G(w,z)/abs(F1(w))**2; return [dz.real,dz.imag,dw.real,dw.imag]
def Ham(z,w): return .5*np.log((1-abs(z)**2)*abs(F1(z))*(1-abs(w)**2)*abs(F1(w)))-np.log(abs(1-z*np.conj(w))/abs(z-w))
finv=lambda w:(-1+np.sqrt(1+4*a*w))/(2*a)
ph=np.linspace(0,2*np.pi,20001); sp=abs(F1(np.exp(1j*ph))); arc=np.concatenate([[0],np.cumsum((sp[1:]+sp[:-1])/2*np.diff(ph))]); Lp=arc[-1]
f,axs=plt.subplots(1,2,figsize=(6.3,3.1)); W0=.1-.2j; v=np.exp(.5j)
def chord(p,v):
    k=lambda l:abs(finv(p+l*v))-1; return brentq(k,.02,3)
bp=[W0]; pt,vv=W0,v; arcs=[]
for i in range(2):
    l=chord(pt,vv); hit=pt+l*vv; t1=np.angle(finv(hit)); tn=1j*np.exp(1j*t1)*F1(np.exp(1j*t1)); tn/=abs(tn); c=(vv*np.conj(tn)).real
    s=np.interp(t1%(2*np.pi),ph,arc); s2=(s+Lp/2*(1-c/np.sqrt(1+c*c))); t2=np.interp(s2%Lp,arc,ph); out=F(np.exp(1j*t2)); tn=1j*np.exp(1j*t2)*F1(np.exp(1j*t2)); tn/=abs(tn); vv=c*tn+np.sqrt(1-c*c)*1j*tn; bp+= [hit,out]; pt=out
bp.append(pt+chord(pt,vv)*vv); v_out=vv
print("scaled errors at second wall exit")
for ax,sg in zip(axs,(.1,.02)):
    for s_ in ((sg,) if sg==.1 else (.05,.02)):
        lo,hi=s_/2,s_*2
        fR=lambda R:Ham(finv(W0+R*(-1j*v)),finv(W0))-np.log(s_)
        R=brentq(fR,lo,hi); z,w=finv(W0+R*(-1j*v)),finv(W0)
        sol=solve_ivp(rhs,[0,s_*11],[z.real,z.imag,w.real,w.imag],method="DOP853",rtol=1e-9,atol=1e-11,dense_output=True,max_step=s_*.2)
        Z=F(sol.y[0]+1j*sol.y[1]); Wt=F(sol.y[2]+1j*sol.y[3]); en=Ham(sol.y[0]+1j*sol.y[1],sol.y[2]+1j*sol.y[3])
        u=bp[4]; tgt=(bp[5]-u)/abs(bp[5]-u); dd=np.abs(((Wt-u)*np.conj(tgt)).imag); al=((Wt-u)*np.conj(tgt)).real; ta=sol.t/s_
        m=(al>.5)&(al<.7)&(np.abs(Z-Wt)<3*s_)&(ta>5); 
        print("sigma",s_,"energy drift",np.ptp(en),"offset from billiard ray",dd[m].min() if m.any() else None)
    e=F(np.exp(1j*ph)); ax.plot(e.real,e.imag,"k",lw=1); ax.plot(Wt.real,Wt.imag,"k",lw=.7); ax.plot(Z.real,Z.imag,"k",lw=.5,ls="--"); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(r"$\sigma=%s$"%sg,fontsize=10); ax.plot(W0.real,W0.imag,"ko",ms=3)
save(f,"fig/dipole.pdf")
# 8 disk return after q visits
Tt=lambda c:np.pi*(1-c/np.sqrt(1+c*c))+2*np.arccos(c)-2*np.pi
r=.55; q=5; p=1; c=brentq(lambda c:Tt(c)-2*np.pi*p/q,-r+1e-6,r-1e-6); be=np.arcsin(c/r)
f,axs=plt.subplots(1,2,figsize=(6.3,3)); ax=axs[0]; ax.plot(np.cos(ph),np.sin(ph),"k",lw=1); X=r+0j; pos,ang=X,be; first=None
for j in range(q+1):
    v=np.exp(1j*ang); bb=(pos*np.conj(v)).real; l=-bb+np.sqrt(bb*bb+1-abs(pos)**2); hit=pos+l*v
    end=hit if j<q else X
    ax.plot([pos.real,end.real],[pos.imag,end.imag],"k",lw=.8); mid=pos+.5*(end-pos); ax.annotate("",xy=(mid.real,mid.imag),xytext=((mid-.03*v).real,(mid-.03*v).imag),arrowprops=dict(arrowstyle="->",lw=.8))
    if j<q:
        cc=(v*np.conj(1j*hit)).real; pos=hit*np.exp(1j*np.pi*(1-cc/np.sqrt(1+cc*cc))); ang+=Tt(cc)
    else: print("disk return miss",abs(((X-pos)*np.conj(v)).imag),"turn mod 2pi",(ang-be)/(2*np.pi))
def mu(a0):
    c=r*np.sin(a0); return r*np.sin(a0+q*Tt(c))-c
e=1e-5; Tp=(Tt(c+e)-Tt(c-e))/(2*e); print("mu'",(mu(be+e)-mu(be-e))/(2*e),"formula",q*Tp*(r*np.cos(be))**2)
ax.plot(r,0,"ko",ms=4); ax.text(r-.02,.09,"$X$"); ax.set_aspect("equal"); ax.axis("off")
# 9 ellipse, return with small turn
ax=axs[1]; T=Tab(.75); ell(ax,.75,c="k",lw=1); de=.2; Jv=lambda v:np.array([-v[1],v[0]])
def fl(s,c):
    t=s+2-2*c/np.sqrt(1+c*c); w=np.arccos(c); Ts,Tt_=T.T(s),T.T(t); rot=lambda u,a:np.array([np.cos(a)*u[0]-np.sin(a)*u[1],np.sin(a)*u[0]+np.cos(a)*u[1]]); return t,rot(Ts,-w),rot(Tt_,w)
def turn(s,c): t,v,v2=fl(s,c); return np.arctan2(v[0]*v2[1]-v[1]*v2[0],(v*v2).sum())
s=-.06; c=brentq(lambda c:turn(s,c)-de,-.2,.1); t,v,v2=fl(s,c); a1,a2=T.r(s),T.r(t); M=np.array([[-v[0],-v2[0]],[-v[1],-v2[1]]]); lam=np.linalg.solve(M,a2-a1); Xp=a1-lam[0]*v; print("lam",lam,"X",Xp,"turn",turn(s,c))
if lam[0]>0 and lam[1]>0:
    ax.plot([Xp[0],a1[0]],[Xp[1],a1[1]],"k",lw=.8); ax.plot([a2[0],Xp[0]],[a2[1],Xp[1]],"k",lw=.8,ls="--"); ax.plot(*Xp,"ko",ms=4); ax.text(Xp[0],Xp[1]+.08,"$X$"); xs=np.linspace(s,t,200); qx=T.r(xs); ax.plot(.96*qx[0],.96*qx[1],"k",lw=.5)
ax.set_aspect("equal"); ax.axis("off"); save(f,"fig/returns.pdf")
print("sec",time.time()-t00)
