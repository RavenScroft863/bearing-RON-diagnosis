import numpy as np
F = np.load("/data/cache/F_w5.npy"); meta = np.load("/data/cache/meta_w5.npy", allow_pickle=True)
brg = np.array([m["brg"] for m in meta]); cond = np.array([m["cond"] for m in meta])
H = {"K001","K003","K004","K006"}; FA = {"KA04","KA15","KA16","KA22","KI01","KI16","KI18"}
Z = np.column_stack([F[:,0], np.log(F[:,1]+1), F[:,2], np.log(F[:,3]+1), np.log(F[:,4]+1)])
Z = np.where(np.isfinite(Z), Z, 0)
base = {c: np.median(Z[np.isin(brg,list(H)) & (cond==c)],0) for c in sorted(set(cond))}
keep = np.isin(brg, list(H|FA))
Zr = Z[keep] - np.vstack([base[c] for c in cond[keep]])
y = np.isin(brg[keep], list(FA)).astype(int); b = brg[keep]
te, tr = np.where(b=="K001")[0], np.where(b!="K001")[0]
mu, sd = Zr[tr].mean(0), Zr[tr].std(0)+1e-9
A, B = (Zr[tr]-mu)/sd, (Zr[te]-mu)/sd
w = A[y[tr]==1].mean(0)-A[y[tr]==0].mean(0); w/=np.linalg.norm(w)+1e-9
sA, sB = A@w, B@w
print("w",np.round(w,3)); print("A: health mean %.3f std %.3f | fault mean %.3f std %.3f"%(sA[y[tr]==0].mean(),sA[y[tr]==0].std(),sA[y[tr]==1].mean(),sA[y[tr]==1].std()))
print("B(K001, healthy) mean %.3f std %.3f"%(sB.mean(), sB.std()))
print("AUC on training folds (sanity):", ((sA[y[tr]==1]>np.median(sA)).mean()))
for nm,c in (("healthy",0),("outer",1),("inner",2)):
    pass
