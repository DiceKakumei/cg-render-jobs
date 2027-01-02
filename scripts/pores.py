"""元画像の毛穴・皺を、顔の凹凸画像と色の画像へ移す。 python work/pores.py <元の素材の頭> <正面の描画> <出力の頭>"""
import sys,numpy as np,cv2,shutil
src,ren,dst=sys.argv[1:4]; D=np.load(src+'.npz'); V,F,UV=D['V'],D['F'],D['UV']; rd=lambda p:cv2.imdecode(np.fromfile(p,np.uint8),-1); G=lambda a,s:cv2.GaussianBlur(a,(0,0),s); ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
h=rd(src+'_h.png').astype(np.float32); col=rd(src+'_col.png').astype(np.float32); N=h.shape[0]; R=rd('face/ref/A_face_front.png')[...,:3].astype(np.float32); I=rd(ren)[...,:3].astype(np.float32); lum=lambda a:a@np.array([.114,.587,.299],np.float32)
# 元画像を描画の目鼻の位置へ合わせる(なめらかな流れだけ)
n8=lambda a:np.clip((a-G(a,40))/(np.sqrt(G((a-G(a,40))**2,40))+4)*40+128,0,255).astype(np.uint8); f=cv2.DISOpticalFlow_create(2).calc(n8(G(lum(I),2)),n8(G(lum(R),2)),None); f=np.dstack([G(cv2.medianBlur(f[...,i],5),22) for i in (0,1)]); gx,gy=np.meshgrid(np.arange(1024,dtype=np.float32),np.arange(1024,dtype=np.float32)); W=cv2.remap(R,gx+f[...,0],gy+f[...,1],cv2.INTER_CUBIC)
# 使う所: 顔の前だけ。目・眉・口・髪を除く
L=lum(W); E=np.zeros((1024,1024),np.float32); cv2.ellipse(E,(512,520),(172,262),0,0,360,1,-1)
dark=(L<.72*G(L,28)).astype(np.uint8); dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); hair=(G(abs(L-G(L,2)),6)>11).astype(np.uint8)
E*=1-cv2.dilate(cv2.morphologyEx(dark|hair,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),np.ones((15,15),np.uint8))
iris=D['iris']; eye=D['eye']; px=lambda x,y,z:(512+x/.000354*2.5/(y+2.52),455-(z-1.681)/.000354*2.5/(y+2.52)); lz=V[:int(D['n'])][D['lip']>.5]; lx,ly=px(lz[:,0],lz[:,1],lz[:,2])
for s in (1,-1): c=px(s*eye[0],-.1,eye[2]); cv2.ellipse(E,tuple(int(q) for q in c),(54,24),0,0,360,0,-1)
cv2.rectangle(E,(int(lx.min())-8,int(ly.min())-5),(int(lx.max())+8,int(ly.max())+5),0,-1); E=G(cv2.erode(E,np.ones((9,9))),6)
# 明るさの細かい差(光の当たり方で割る)。毛穴=σ0.5〜2.5、皺=σ2.5〜9
q=L/np.maximum(G(L,9),12); pore=q-G(q,2.5); wr=(G(q,1.2)-1)-0*q; lim=lambda a,p:np.clip(a,-np.percentile(abs(a[E>.5]),p),np.percentile(abs(a[E>.5]),p)); pore=lim(pore,98.5); wr=lim(wr,98)
# 27歳の浅い皺を線で足す(元画像にある皺の場所): 額3本・眉間・目の下・目尻・ほうれい線
Z=np.zeros((1024*2,1024*2),np.float32); rg=np.random.default_rng(5)
def line(P,d,w):
    P=np.array(P,float); t=np.linspace(0,1,80); k=np.linspace(0,1,len(P)); X=np.c_[np.interp(t,k,P[:,0]),np.interp(t,k,P[:,1])]
    for _ in range(40): X[1:-1]=.25*X[:-2]+.5*X[1:-1]+.25*X[2:]
    X[:,1]+=np.convolve(rg.normal(0,1.6,99),np.ones(9)/9,'same')[:80]; a=np.sin(np.pi*t)**.6*(.75+.5*np.convolve(rg.random(99),np.ones(11)/11,'same')[:80]); T=np.zeros_like(Z)
    for i in range(79): cv2.line(T,tuple(int(v*2) for v in X[i]),tuple(int(v*2) for v in X[i+1]),float(a[i]),2)
    T=G(T,w*2); T/=max(T.max(),1e-6); np.add(Z,d*(T-.45*G(T,w*5)),out=Z)
ex,ey=px(eye[0],-.1,eye[2]); dx=ex-512
for y0,d in ((250,.45),(277,.75),(304,.5)): line([(432,y0+2),(462,y0-5),(492,y0-1),(514,y0+6),(540,y0+1),(572,y0-5),(604,y0+3)],d,2.6)
for s in (1,-1):
    m=lambda P:[(512+s*(x),y) for x,y in P]
    line(m([(13,ey-66),(10,ey-48),(13,ey-32)]),.8,2.0)
    line(m([(dx-42,ey+20),(dx-14,ey+33),(dx+22,ey+35),(dx+48,ey+24)]),1.1,1.9); line(m([(dx-36,ey+30),(dx-6,ey+46),(dx+26,ey+48)]),.6,1.8)
    for a,b in ((-9,-16),(2,1),(13,19)): line(m([(dx+54,ey+a),(dx+68,ey+(a+b)/2),(dx+84,ey+b)]),.5,1.2)
    line(m([(45,545),(58,565),(68,590),(74,612)]),1.1,3.2); line(m([(52,560),(62,584),(66,604)]),.35,1.3)
Z=cv2.resize(Z,(1024,1024),interpolation=cv2.INTER_AREA)
# 画素ごとの頭の位置と向き
T_=V[F[:,:4]]; nf=np.cross(T_[:,2]-T_[:,0],T_[:,3]-T_[:,1]); vn=np.zeros_like(V); [np.add.at(vn,F[:,i],nf) for i in range(4)]; vn/=np.linalg.norm(vn,axis=1,keepdims=True)+1e-12; vn*=np.sign((vn[:,1]*(V[:,1]+.0)).sum())
K=64; t=(np.arange(K)+.5)/K; a,b=np.meshgrid(t,t); B=np.stack([(1-a)*(1-b),a*(1-b),a*b,(1-a)*b],-1).reshape(-1,4); pos=np.zeros((N,N,4),np.float32)
for i in range(0,len(UV),400):
    u=np.einsum('kj,njc->nkc',B,UV[i:i+400]); p=np.einsum('kj,njc->nkc',B,np.dstack([V[F[i:min(i+400,len(UV))]],vn[F[i:min(i+400,len(UV))],1]])); X=np.clip((u[...,0]*N).astype(int),0,N-1); Y=np.clip(((1-u[...,1])*N).astype(int),0,N-1); pos[Y,X]=p
ok=pos[...,2]>0; PX,PY=(a.astype(np.float32) for a in px(pos[...,0],pos[...,1],pos[...,2])); S=lambda a:cv2.remap(a.astype(np.float32),PX,PY,cv2.INTER_CUBIC)*ok
face=ss((-pos[...,3]-.35)/.3)*ss((-pos[...,1]-.045)/.02)*ok; m=np.clip(S(E),0,1)*face; fm=face*(pos[...,2]>1.55)
AP,AW,AL=(float(v) for v in (sys.argv[4:7] or (17000,14000,8500)))      # 65535=2mm
dh=m*(AP*S(pore)+AW*S(wr-G(wr,9)))-AL*S(Z)*fm; h2=h+dh
hue=W/np.maximum(L[...,None],12); hue=hue-G(hue,14); red=np.clip(hue[...,2]-hue.mean(-1),0,.10); c=m[...,None]*(.35*S(pore)[...,None]+S(red)[...,None]*np.array([-.9,-.7,.5],np.float32)); c=c-(S(np.clip(Z,0,1))*fm)[...,None]*np.array([.095,.085,.065],np.float32)      # 赤みだけ移す(元画像のテカりの白を移すと、灰緑に濁る)
yy,xx=np.mgrid[:E.shape[0],:E.shape[1]].astype(np.float32); el=lambda x,y,a,b: np.clip(1.6-1.6*((xx-x)**2/a**2+(yy-y)**2/b**2),0,1)      # ひげのそり跡: 鼻の下・あご・あごの横(薄く)
st=S(G(np.maximum(np.maximum(el(511,614,66,24),el(512,732,72,52)),.5*el(512,715,150,95)*(yy>655)),5))*m; dots=G((np.random.default_rng(7).random(st.shape)<.035).astype(np.float32),.7)*3
c=c+st[...,None]*np.array([-.005,-.028,-.050],np.float32)-(st*dots)[...,None]*.16
col2=col*(1+np.clip(c,-.3,.3))
for e,a,t_ in (('_h',h2,np.uint16),('_col',col2,np.uint8)): cv2.imencode('.png',np.clip(a,0,np.iinfo(t_).max).astype(t_))[1].tofile(dst+e+'.png')
shutil.copy(src+'.npz',dst+'.npz'); print('流れ px',abs(f).mean().round(2),abs(f).max().round(1),'向き',(vn[:int(D['n']),1][V[:int(D['n']),1]<-.1]).mean().round(2),'使う画素',int((m>.5).sum()),'凹凸 mm 99%',(np.percentile(abs(dh[m>.5]),99)/65535*2).round(3),'皺の深さ mm',(AL*S(Z)*fm).max()/65535*2)
v=W*E[...,None]+W*.35*(1-E[...,None]); z=np.repeat((128+Z*110)[...,None],3,2)*.5+W*.5; cv2.imencode('.jpg',np.clip(np.hstack([v,z]),0,255).astype(np.uint8)[150:850])[1].tofile('work/pmask.jpg')
