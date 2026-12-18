"""قراءة المقاطع الأربعة بالتتابع واحترام منطقتي التقييم الزمنية والمكانية."""

from pathlib import Path
import numpy as np
import cv2

VIDEOS=('highway','office','pedestrians','PETS2006')

def load(p,mode):
    # نقرأ البايتات أولاً حتى تعمل المسارات التي تحتوي على أسماء عربية في ويندوز.
    im=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),mode)
    if im is None:
        raise ValueError(p)
    return im

def sequence(root,name,quick):
    # نبحث عن مجلد واحد لكل فيديو لتجنب خلط نسختين من البيانات.
    candidates=[p.parent for p in Path(root).rglob('temporalROI.txt')
                if p.parent.name.lower()==name.lower()]
    if len(candidates)!=1:
        raise ValueError(f'Expected one extracted folder for {name}, found {len(candidates)}')
    folder=candidates[0]
    # الحدان الأول والأخير داخلان في التقييم. تُستخدم الإطارات الأسبق للتهيئة فقط.
    start,end=map(int,(folder/'temporalROI.txt').read_text().split())
    # نطبّق المنطقة المحددة للفيديو ونستبعد البكسلات الواقعة خارجها.
    spatial=load(folder/'ROI.bmp',0)>0
    if quick:
        # في العرض نقيّم أول 90 إطاراً معلّماً مع الإبقاء على فترة التهيئة كاملة.
        end=min(end,start+89)
    for idx in range(1,end+1):
        frame=load(folder/'input'/f'in{idx:06}.jpg',1)
        mask=None
        # لا نقرأ المرجع قبل بداية الفترة. لا يُمرّر المرجع إلى نموذج الخلفية.
        if idx>=start:
            mask=load(folder/'groundtruth'/f'gt{idx:06}.png',0)
            mask[~spatial]=85
        yield idx, frame, mask
