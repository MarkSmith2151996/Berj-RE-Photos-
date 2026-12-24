import sys,random;pass
from net import *
import os;I=os.environ['RE_IN']+'/';O='./'
g=lambda n:cv2.imread(I+n,0)>0
r=cv2.imread(I+'00-photo_original.jpg');d=cv2.imread(I+'01-daylight_daylight.png');c=cv2.imread(I+'04-clear_cleared.png')
s=d.shape[1]/W0
body=g('03-masks_envelope.png')|g('03-masks_body.png')
al=allowed(body,g('03-masks_shadow.png'),g('03-masks_paint.png'),s)
guard(d,('after',c),('allowed',al))
spots,lab,hot,t,lost=flag(d,c,al,s)
tight=dil(g('03-masks_body.png'),max(1,round(3*s)))|g('03-masks_shadow.png')|dil(g('03-masks_paint.png'),max(1,round(3*s)))  # never written: car, shadow, old paint
low=(lost>t/3)&(cv2.absdiff(d,c).max(2)>0)&~al             # grow each spot to the edge of the lost thing
def region(o):
    x0,y0,x1,y1=o['box'];p=round(60*s);X0,Y0=max(0,x0-p),max(0,y0-p);X1,Y1=min(d.shape[1],x1+p),min(d.shape[0],y1+p)
    sl=np.s_[Y0:Y1,X0:X1];seed=(lab[sl]==o['label'])&hot[sl]
    m=low[sl]|seed;n,l2=cv2.connectedComponents(cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,k(round(5*s))))
    keep=np.unique(l2[seed]);keep=keep[keep>0]
    q=np.isin(l2,keep)
    q=cv2.morphologyEx(np.pad(q,40).astype('uint8'),cv2.MORPH_CLOSE,k(round(16*s)))   # whole shapes, not only their edges
    cs,_=cv2.findContours(q,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(q,cs,-1,1,-1);q=q[40:-40,40:-40]
    q=dil(q,round(5*s))&~tight[sl]
    return sl,q
def patch(base,sl,q):
    out=base.copy();a=cv2.GaussianBlur(q.astype('float32'),(0,0),1.5*s);a=np.clip((a-.5)*2+.35,0,1)*q
    a=a[...,None];out[sl]=np.where(q[...,None],(out[sl]*(1-a)+d[sl]*a).round().astype('uint8'),out[sl]);return out
json.dump([],open(O+'dummy','w'))
if __name__=='__main__':
    items=[]
    for o in spots:
        sl,q=region(o);items.append((o['id'],sl,q,'real'))
    # planted bad fixes: the biggest removed vehicles come back, chosen by size only
    it=[i for i in json.load(open(I+'03-masks_items.json')) if i['decision']=='remove' and i['kind']=='vehicle']
    it.sort(key=lambda i:-i['body_px'])
    for n,i in enumerate(it[4:7]):
        x0,y0,x1,y1=i['box'];w=x1-x0;sl=np.s_[y0:y1,x0+w//3:x1];items.append((f'BAD{n+1}',sl,body[sl],'bad'))
    np.save(O+'items.npy',np.array(items,dtype=object),allow_pickle=True)
    print('regions px',sum(int(q.sum()) for _,_,q,_ in items if _ !='bad'))
    H,W=d.shape[:2]
    for rv in(1,2):
        rnd=random.Random(1000+rv);order=list(range(len(items)));rnd.shuffle(order);key={};cards=[]
        for n,i in enumerate(order,1):
            name,sl,q,kind=items[i];f=patch(c,sl,q);flip=rnd.random()<.5
            ys,xs=np.nonzero(q);x0,x1=xs.min()+sl[1].start,xs.max()+sl[1].start;y0,y1=ys.min()+sl[0].start,ys.max()+sl[0].start
            w=max(x1-x0+70,200);h=max(y1-y0+60,130);w=max(w,int(h*520/330));h=max(h,int(w*330/520));w=min(w,W);h=min(h,H)
            X=min(max(0,(x0+x1)//2-w//2),W-w);Y=min(max(0,(y0+y1)//2-h//2),H-h)
            A,B=(f,c) if flip else(c,f)
            row=[cv2.resize(m[Y:Y+h,X:X+w],(520,330),interpolation=cv2.INTER_CUBIC if w<520 else cv2.INTER_AREA) for m in(r,A,B)]
            for q2,l in zip(row,(f'{n} ORIGINAL','A','B')):cv2.putText(q2,l,(8,28),0,.9,(0,0,0),5);cv2.putText(q2,l,(8,28),0,.9,(0,255,255),2)
            cards.append(np.hstack([np.pad(q2,((4,4),(4,4),(0,0))) for q2 in row]));key[n]=dict(id=name,fix='A' if flip else 'B')
        import os;D=f'{O}rev{rv}';os.makedirs(D,exist_ok=True)
        for p,a in enumerate(range(0,len(cards),6),1):cv2.imwrite(f'{D}/page{p:02d}.jpg',np.vstack(cards[a:a+6]),[1,92])
        json.dump(key,open(f'{O}key{rv}.json','w'));print(rv,len(cards),p)
