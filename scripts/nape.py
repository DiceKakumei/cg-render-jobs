import sys,numpy as np,cv2,shutil
src,dst=sys.argv[1:3]; D=np.load(src+'.npz'); V,F,UV=D['V'],D['F'],D['UV']; rd=lambda p:cv2.imdecode(np.fromfile(p,np.uint8),-1)
h=rd(src+'_h.png'); N=h.shape[0]; ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
# 首だけ凹凸を中間の値(平ら)へ。うしろは z 1.605 から下、前(あごの下)は 1.562 から下。細かい毛穴は残す
y=V[:,1]; w=ss((1.562+.045*ss((y+.005)/.035)-V[:,2])/.016); m=np.zeros((N,N),np.float32); K=12; t=np.arange(K)/K
for f,u in zip(F[:len(UV)],UV):
    k=w[f]
    if k.max()<=0: continue
    P=np.c_[u[:,0]*N,(1-u[:,1])*N]; B=lambda X,a,b:(1-a)*(1-b)*X[0]+a*(1-b)*X[1]+a*b*X[2]+(1-a)*b*X[3]
    for a in t:
        for b in t: cv2.fillConvexPoly(m,np.round(np.array([B(P,a+i/K,b+j/K) for i,j in ((0,0),(1,0),(1,1),(0,1))])).astype(np.int32),float(B(k,a+.5/K,b+.5/K)))
mid=32768. if h.dtype==np.uint16 else 128.; f=h.astype(np.float32); fine=f-cv2.GaussianBlur(f,(0,0),3.4); lim=np.percentile(abs(fine),80)
m2=cv2.dilate(m,np.ones((9,9))); m=np.where(m>0,m,m2); h2=f*(1-m)+(mid+np.clip(fine,-lim,lim))*m
cv2.imencode('.png',np.clip(h2,0,np.iinfo(h.dtype).max).astype(h.dtype))[1].tofile(dst+'_h.png'); [shutil.copy(src+e,dst+e) for e in ('.npz','_col.png')]
print('首の凹凸の幅 前/後',np.ptp(f[m>.99]).round(),np.ptp(h2[m>.99]).round(),'中間',np.median(f),'首以外の差',abs(h2-f)[m==0].max())
q=lambda a:cv2.resize((a/257).astype(np.uint8),(900,900)); cv2.imencode('.jpg',np.hstack([q(h2),q(m*65535)]))[1].tofile('work/nape.jpg')
