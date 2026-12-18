"""فحص معاملة الظلال والبكسلات المتجاهلة وتوقف الجسم بين إطارين."""

import numpy as np
from model import Motion
from evaluate import measure,scores
# نختبر القيم الخمس ونضع تنبؤات مقصودة في المناطق التي يجب تجاهلها.
truth=np.uint8([[0,50,85,170,255,255]])
pred=np.uint8([[0,255,255,255,0,255]])
assert measure(pred,truth).tolist()==[1,1,1]
assert scores(1,1,1)==[.5,.5,.5]
m=Motion('Diff')
a=np.zeros((48,48,3),np.uint8)
assert not m.apply(a).any()
# ندخل مربعاً فيظهر الفرق، ثم نعيد الإطار ذاته فيختفي الفرق.
a[10:32,10:32]=255
assert m.apply(a)[20,20]==255
assert not m.apply(a).any()
print('PASS: ROI labels, shadows, F1 and stationary object')
