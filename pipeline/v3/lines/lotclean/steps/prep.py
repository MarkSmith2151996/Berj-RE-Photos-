from masks2 import *
YL=int(np.nonzero((cv2.imread(I+'03-masks_lot.png',0)>0).any(1))[0][0])//10*10;q=np.s_[YL-70:d.shape[0]]
S1=cv2.imread(I+'03-masks_shadow.png',0)>0;B1=cv2.imread(I+'03-masks_body.png',0)>0;lot=cv2.imread(I+'03-masks_lot.png',0)>0
np.savez('band.npz',body=body[q],DL=DL[q],shadow2=shadow2[q],S1=S1[q],B1=B1[q],lot=lot[q],s=s)
