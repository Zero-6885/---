# -*- coding: utf-8 -*-
# =============================================================================
#  人工智能在电网潮流计算中的应用 -- 配图复现代码
# =============================================================================
#  本脚本对应《人工智能在电网潮流计算中的应用_课程设计报告》中全部插图的生成逻辑。
#  运行后复现报告中的 5 幅配图与 2 张表:
#      fig1_convergence.png   牛顿-拉夫逊收敛曲线 (报告 图1)
#      fig2_scatter.png       预测值-真值 散点图 (报告 图2)
#      fig3_error_hist.png    电压幅值误差直方图 (报告 图3)
#      fig4_time_compare.png  牛顿法 vs 神经网络 单样本耗时对比 (报告 图4)
#      fig5_node_mae.png      各 PQ 节点误差对比 (报告 图5)
#      table_baseline.txt     基准潮流解 (报告 表1)
#      table_accuracy.txt     精度对比 (报告 表2)
#  依赖: numpy / matplotlib  (无需 GPU, 无需 PyTorch, 纯 numpy 手写 MLP + Adam)
#  运行: python3 复现代码_人工智能电网潮流计算.py  [可选: 图片输出目录]
# =============================================================================
import os, time, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
np.random.seed(2026)

# ---- 1. IEEE 14 节点标准数据 (p.u., 基准 100 MVA) ----
NB = 14
# 支路: (from, to, R, X, B_total, tap)  节点号从 1 开始; B_total 为整条线路充电电纳
LINES = [
    (1,2,0.01938,0.05917,0.520,0.0),
    (1,3,0.05403,0.22304,0.492,0.0),
    (2,3,0.04699,0.19797,0.358,0.0),
    (2,4,0.05811,0.17615,0.264,0.0),
    (2,5,0.05691,0.17388,0.264,0.0),
    (3,4,0.06701,0.17103,0.264,0.0),
    (4,5,0.01335,0.04211,0.000,0.0),
    (4,7,0.00000,0.20912,0.000,0.978),
    (4,9,0.00000,0.55618,0.000,0.969),
    (5,6,0.00000,0.25202,0.000,0.932),
    (6,7,0.00000,0.17615,0.000,0.0),
    (7,8,0.00000,0.17615,0.000,1.000),
    (7,9,0.00000,0.11001,0.000,0.0),
    (9,10,0.00000,0.07070,0.000,0.0),
    (10,11,0.04753,0.16340,0.000,0.0),
    (10,12,0.05151,0.18344,0.000,0.0),
    (10,13,0.08656,0.20724,0.000,0.0),
    (12,13,0.02470,0.06380,0.000,0.0),
    (13,14,0.02220,0.09999,0.000,0.0),
]
SHUNT_B = {9:0.19, 14:0.09}                    # 并联补偿(容性)
LOAD = {2:(21.7,12.7),3:(24.47,15.19),4:(14.56,7.6),5:(18.8,13.7),
        6:(11.8,7.5),9:(20.32,11.02),10:(7.0,2.3),11:(10.32,7.4),
        12:(17.06,12.92),13:(13.24,7.08),14:(12.19,9.09)}
GEN_P = {2:40.0}                                # 发电机有功出力(MW), PV 节点净注入 = Pg - Pd
PV_SET = {2:1.045,3:1.01,6:1.07,8:1.09}         # PV 节点定电压
SLACK = 1                                       # 平衡节点, V=1.06, theta=0
PV_NODES = [2,3,6,8]
PQ_NODES = [4,5,7,9,10,11,12,13,14]

def idx(i): return i-1

def build_Ybus():
    Y = np.zeros((NB,NB), dtype=complex)
    for (f,t,R,X,B,tap) in LINES:
        if R==0 and X==0: continue
        y = 1.0/(R+1j*X); ysh = 1j*(B/2.0)
        if tap==0.0: tap=1.0
        Y[idx(f),idx(f)] += y/tap**2 + ysh
        Y[idx(t),idx(t)] += y + ysh
        Y[idx(f),idx(t)] += -y/tap
        Y[idx(t),idx(f)] += -y/tap
    for b,Bv in SHUNT_B.items():
        Y[idx(b),idx(b)] += 1j*Bv
    return Y

def make_S(P_dict, Q_dict):
    # 各节点净注入 = 发电 - 负荷; 负荷按 -Pd/-Qd 计入, PV 节点叠加 GEN_P
    S = np.zeros(NB, dtype=complex)
    for n in LOAD:
        p = P_dict.get(n, LOAD[n][0]); q = Q_dict.get(n, LOAD[n][1])
        S[idx(n)] = -(p+1j*q)/100.0
    for n,pg in GEN_P.items():
        S[idx(n)] += (pg/100.0 + 0j)
    return S

def nr_powerflow(Y, S_inj, V0=None, theta0=None, tol=1e-8, maxit=40, history=False):
    pq = np.array([n-1 for n in PQ_NODES]); pv = np.array([n-1 for n in PV_NODES])
    nPQ=len(pq); nPV=len(pv)
    V=np.ones(NB); theta=np.zeros(NB)
    if V0 is not None: V=V0.copy()
    if theta0 is not None: theta=theta0.copy()
    for n in PV_SET: V[idx(n)]=PV_SET[n]
    V[idx(SLACK)]=1.06
    P=S_inj.real.copy(); Q=S_inj.imag.copy()
    mis_hist=[]; it=0
    for it in range(1,maxit+1):
        Vc=V*np.exp(1j*theta); Scalc=Vc*np.conj(Y@Vc)
        Pcalc=Scalc.real; Qcalc=Scalc.imag
        dP=P[pq]-Pcalc[pq]; dQ=Q[pq]-Qcalc[pq]; dP_pv=P[pv]-Pcalc[pv]
        mis=np.concatenate([dP_pv,dP,dQ]); m=np.max(np.abs(mis))
        if history: mis_hist.append(m)
        if m<tol: break
        nn=nPV+2*nPQ; J=np.zeros((nn,nn))
        order_th=np.concatenate([pv,pq]); order_Peq=np.concatenate([pv,pq])
        col_of_th={node:r for r,node in enumerate(order_th)}
        col_of_V={node:nPV+nPQ+r for r,node in enumerate(pq)}
        def dPdTh(i,j):
            if i==j: return -Qcalc[i]-Y[i,i].imag*V[i]**2
            return V[i]*V[j]*(Y[i,j].real*np.sin(theta[i]-theta[j])-Y[i,j].imag*np.cos(theta[i]-theta[j]))
        def dPdV(i,j):
            if i==j: return Pcalc[i]/V[i]+Y[i,i].real*V[i]
            return V[i]*(Y[i,j].real*np.cos(theta[i]-theta[j])+Y[i,j].imag*np.sin(theta[i]-theta[j]))
        def dQdTh(i,j):
            if i==j: return Pcalc[i]-Y[i,i].real*V[i]**2
            return -(V[i]*V[j]*(Y[i,j].real*np.cos(theta[i]-theta[j])+Y[i,j].imag*np.sin(theta[i]-theta[j])))
        def dQdV(i,j):
            if i==j: return Qcalc[i]/V[i]-Y[i,i].imag*V[i]
            return V[i]*(Y[i,j].real*np.sin(theta[i]-theta[j])-Y[i,j].imag*np.cos(theta[i]-theta[j]))
        for ri,ni in enumerate(order_Peq):
            for nj in order_th: J[ri,col_of_th[nj]]=dPdTh(ni,nj)
            for nj in pq: J[ri,col_of_V[nj]]=dPdV(ni,nj)
        base=nPV+nPQ
        for ri,ni in enumerate(pq):
            for nj in order_th: J[base+ri,col_of_th[nj]]=dQdTh(ni,nj)
            for nj in pq: J[base+ri,col_of_V[nj]]=dQdV(ni,nj)
        dx=np.linalg.solve(J,mis); k=0
        for n in pv: theta[n]+=dx[k]; k+=1
        for n in pq: theta[n]+=dx[k]; k+=1
        for n in pq: V[n]+=dx[k]; k+=1
    return V,theta,it,(np.array(mis_hist) if mis_hist else np.array([]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["WenQuanYi Zen Hei","Noto Sans CJK SC","SimHei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False

Y=build_Ybus(); S_base=make_S({}, {})
V_base,th_base,it_base,hist=nr_powerflow(Y,S_base,history=True)
print("[基准] 牛顿法收敛迭代 %d 步, 末步最大失配 %.2e" % (it_base, hist[-1]))

fig,ax=plt.subplots(figsize=(7,4.5))
ax.semilogy(range(1,len(hist)+1),hist,"o-",lw=2,color="#1f4e79")
ax.axhline(1e-8,ls="--",color="#c0392b",label="收敛阈值 1e-8")
ax.set_xlabel("牛顿-拉夫逊迭代次数"); ax.set_ylabel("最大功率失配 (p.u., log)")
ax.set_title("IEEE 14 节点牛顿-拉夫逊交流潮流收敛曲线")
ax.grid(True,which="both",alpha=0.3); ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR,"fig1_convergence.png"),dpi=150); plt.close(fig)

with open(os.path.join(FIG_DIR,"table_baseline.txt"),"w",encoding="utf-8") as f:
    f.write("节点\t电压幅值(p.u.)\t相角(度)\n")
    for n in range(1,NB+1):
        f.write("%d\t%.4f\t%.2f\n" % (n, V_base[n-1], np.degrees(th_base[n-1])))

# ---- 3. 蒙特卡洛负荷扰动数据集 (±30%) ----
N_SCEN=5000; load_nodes=list(LOAD.keys())
X_list=[];Y_list=[]; pq_arr=np.array([n-1 for n in PQ_NODES])
for s in range(N_SCEN):
    Pd={};Qd={}
    for n in load_nodes:
        p0,q0=LOAD[n]; Pd[n]=p0*(1+np.random.uniform(-0.30,0.30)); Qd[n]=q0*(1+np.random.uniform(-0.30,0.30))
    S=make_S(Pd,Qd)
    Vf,thf,itf,h=nr_powerflow(Y,S,V0=V_base,theta0=th_base,maxit=25,history=True)
    if len(h)==0 or h[-1]>1e-6: continue
    xfeat=np.array([v/100.0 for n in load_nodes for v in (Pd[n],Qd[n])])
    ytar=np.concatenate([Vf[pq_arr],np.degrees(thf[pq_arr])])
    X_list.append(xfeat);Y_list.append(ytar)
X=np.array(X_list);Ytar=np.array(Y_list)
print("[数据集] 收敛场景 %d 个, 输入维=%d, 输出维=%d" % (X.shape[0],X.shape[1],Ytar.shape[1]))

# ---- 4. 纯 numpy MLP (128x128x128, tanh, Adam, 早停) ----
def standardize(A,mu=None,sd=None):
    if mu is None: mu=A.mean(0); sd=A.std(0)+1e-8
    return (A-mu)/sd, mu, sd
n_in,n_out=X.shape[1],Ytar.shape[1]
perm=np.random.permutation(len(X))
nA=int(0.8*len(perm));nB=int(0.9*len(perm))
Xtr,Ytr=X[perm[:nA]],Ytar[perm[:nA]]
Xva,Yva=X[perm[nA:nB]],Ytar[perm[nA:nB]]
Xte,Yte=X[perm[nB:]],Ytar[perm[nB:]]
Xtr_s,mux,sdx=standardize(Xtr); Xva_s,_,_=standardize(Xva,mux,sdx); Xte_s,_,_=standardize(Xte,mux,sdx)
ytr_mu,ytr_sd=Ytr.mean(0),Ytr.std(0)+1e-8
Ytr_s=(Ytr-ytr_mu)/ytr_sd; Yva_s=(Yva-ytr_mu)/ytr_sd
def init(a,b): return np.random.randn(a,b)*np.sqrt(2.0/a)
sizes=[n_in,128,128,128,n_out]
W=[init(sizes[i],sizes[i+1]) for i in range(len(sizes)-1)]
Bb=[np.zeros(sizes[i+1]) for i in range(len(sizes)-1)]
def forward(W,Bb,Xb):
    act=[Xb]; A=Xb
    for l in range(len(W)):
        Z=A@W[l]+Bb[l]; A=np.maximum(0.0,Z) if l<len(W)-1 else Z; act.append(A)
    return act
mW=[np.zeros_like(w) for w in W]; vW=[np.zeros_like(w) for w in W]
mB=[np.zeros_like(b) for b in Bb]; vB=[np.zeros_like(b) for b in Bb]
b1,b2,eps,lr,wd=0.9,0.999,1e-8,3e-3,1e-4
N=len(Xtr_s); bs=128; epoch=0; best=1e18; bestp=None; patience=200; wait=0; tmax=time.time()+240
while epoch<6000 and time.time()<tmax:
    epoch+=1; idxs=np.random.permutation(N)
    for i in range(0,N,bs):
        bidx=idxs[i:i+bs]; xb=Xtr_s[bidx]; yb=Ytr_s[bidx]; m=len(xb)
        act=forward(W,Bb,xb); dA=(2.0/m)*(act[-1]-yb)
        gW=[np.zeros_like(w) for w in W]; gB=[np.zeros_like(b) for b in Bb]
        for l in range(len(W)-1,-1,-1):
            dZ=dA if l==len(W)-1 else dA*(act[l+1]>0)
            gW[l]=act[l].T@dZ/m + wd*W[l]; gB[l]=dZ.sum(0)/m
            dA=dZ@W[l].T
        for l in range(len(W)):
            mW[l]=b1*mW[l]+(1-b1)*gW[l]; vW[l]=b2*vW[l]+(1-b2)*gW[l]**2
            mB[l]=b1*mB[l]+(1-b1)*gB[l]; vB[l]=b2*vB[l]+(1-b2)*gB[l]**2
            W[l]-=lr*(mW[l]/(1-b1**epoch))/(np.sqrt(vW[l]/(1-b2**epoch))+eps)
            Bb[l]-=lr*(mB[l]/(1-b1**epoch))/(np.sqrt(vB[l]/(1-b2**epoch))+eps)
    va=forward(W,Bb,Xva_s); va_mse=np.mean((va[-1]-Yva_s)**2)
    if va_mse<best-1e-7: best=va_mse; bestp=([w.copy() for w in W],[b.copy() for b in Bb]); wait=0
    else:
        wait+=1
        if wait>=patience: break
W,Bb=bestp
print("[训练] 早停于 epoch=%d, 验证归一化MSE=%.3e" % (epoch,best))

def predict(Xb):
    Xs=(Xb-mux)/sdx; act=forward(W,Bb,Xs); return act[-1]*ytr_sd+ytr_mu
Yhat=predict(Xte); nPQ=len(PQ_NODES)
v_mae=np.mean(np.abs(Yhat[:,:nPQ]-Yte[:,:nPQ])); th_mae=np.mean(np.abs(Yhat[:,nPQ:]-Yte[:,nPQ:]))
print("[评估] 电压幅值 MAE=%.3e p.u. | 相角 MAE=%.4f 度" % (v_mae, th_mae))

Atr=np.hstack([Xtr,np.ones((len(Xtr),1))]); coef,_,_,_=np.linalg.lstsq(Atr,Ytr,rcond=None)
Ylin=np.hstack([Xte,np.ones((len(Xte),1))])@coef
v_mae_lin=np.mean(np.abs(Ylin[:,:nPQ]-Yte[:,:nPQ]))
print("[基线] 线性回归 电压幅值 MAE=%.3e p.u." % v_mae_lin)

t0=time.perf_counter()
for _ in range(200): predict(Xte[:1])
t_nn=(time.perf_counter()-t0)/200
t0=time.perf_counter()
for _ in range(200): nr_powerflow(Y,S_base)
t_nr=(time.perf_counter()-t0)/200
print("[耗时] 牛顿法约 %.2f ms | 网络单样本约 %.1f us | 加速约 %.0f 倍" % (t_nr*1e3,t_nn*1e6,t_nr/t_nn))

fig,axes=plt.subplots(1,2,figsize=(11,4.6))
for a,cii,ttl in [(axes[0],slice(0,nPQ),"电压幅值"),(axes[1],slice(nPQ,2*nPQ),"相角")]:
    a.plot(Yte[:,cii].ravel(),Yhat[:,cii].ravel(),"o",ms=3,alpha=0.5,color="#2980b9")
    lo=min(Yte[:,cii].min(),Yhat[:,cii].min()); hi=max(Yte[:,cii].max(),Yhat[:,cii].max())
    a.plot([lo,hi],[lo,hi],"r--",lw=1.5); a.set_xlim(lo,hi); a.set_ylim(lo,hi)
    a.set_xlabel("牛顿法真值"); a.set_ylabel("网络预测值"); a.set_title("%s: 预测-真值散点" % ttl); a.grid(alpha=0.3)
fig.suptitle("神经网络代理模型预测精度"); fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR,"fig2_scatter.png"),dpi=150); plt.close(fig)

err=(Yhat[:,:nPQ]-Yte[:,:nPQ]).ravel()
fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(err,bins=60,color="#16a085",edgecolor="white"); ax.axvline(0,color="red",ls="--")
ax.set_xlabel("电压幅值预测误差 (p.u.)"); ax.set_ylabel("频数"); ax.set_title("误差分布 (MAE=%.2e p.u.)" % v_mae); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR,"fig3_error_hist.png"),dpi=150); plt.close(fig)

fig,ax=plt.subplots(figsize=(6,4.2)); ax.bar(["牛顿-拉夫逊","神经网络"],[t_nr*1e3,t_nn*1e3],color=["#c0392b","#27ae60"])
ax.set_yscale("log"); ax.set_ylabel("单样本耗时 (ms)"); ax.set_title("求解耗时对比 (加速约 %.0f 倍)" % (t_nr/t_nn))
for i,v in enumerate([t_nr*1e3,t_nn*1e3]): ax.text(i,v,"%.3g" % v,ha="center",va="bottom")
ax.grid(axis="y",alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR,"fig4_time_compare.png"),dpi=150); plt.close(fig)

nv=np.abs(Yhat[:,:nPQ]-Yte[:,:nPQ]).mean(0); nt=np.abs(Yhat[:,nPQ:]-Yte[:,nPQ:]).mean(0)
fig,ax=plt.subplots(figsize=(8,4.2)); xx=np.arange(nPQ)
ax.bar(xx-0.2,nv*1e4,0.4,label="电压幅值误差(x1e-4 p.u.)",color="#2980b9")
ax.bar(xx+0.2,nt,0.4,label="相角误差(度)",color="#e67e22")
ax.set_xticks(xx); ax.set_xticklabels(["N%d"%n for n in PQ_NODES]); ax.set_title("各 PQ 节点预测误差"); ax.legend(); ax.grid(axis="y",alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR,"fig5_node_mae.png"),dpi=150); plt.close(fig)

with open(os.path.join(FIG_DIR,"table_accuracy.txt"),"w",encoding="utf-8") as f:
    f.write("方法\t电压幅值MAE(p.u.)\t相角MAE(度)\t单样本耗时\n")
    f.write("线性回归\t%.3e\t-\t-\n" % v_mae_lin)
    f.write("MLP(128x128x128)\t%.3e\t%.4f\t%.1f us\n" % (v_mae,th_mae,t_nn*1e6))
    f.write("牛顿-拉夫逊(真值)\t基准\t基准\t%.2f ms\n" % (t_nr*1e3))

print("图表输出目录:", FIG_DIR)
for fn in ["fig1_convergence.png","fig2_scatter.png","fig3_error_hist.png","fig4_time_compare.png","fig5_node_mae.png"]:
    print("  ",fn,"OK" if os.path.exists(os.path.join(FIG_DIR,fn)) else "缺失")
print("(注: 图与表输出到", FIG_DIR, ")")
