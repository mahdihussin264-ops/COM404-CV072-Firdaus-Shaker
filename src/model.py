"""احتفظ بخلفية مستقلة لكل طريقة ومقطع وأعد قناعاً ثنائياً لكل إطار."""

import cv2
import numpy as np

class Motion:
    def __init__(self,method,t=25,alpha=.02,var=16,size=3):
        self.method=method
        self.t=t
        self.alpha=alpha
        self.ref=None
        if method=='MOG2':
            # نتعلم توزيع الألوان لكل بكسل ونطلب تمييز الظلال عن الجسم المتحرك.
            self.gmm=cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=var,detectShadows=True)
        # الحجم صفر يعطّل التنظيف حتى نتمكن من قياس أثره.
        self.kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size)) if size else None

    def apply(self,bgr):
        if self.method=='MOG2':
            # نحتفظ بالمقدمة 255 وحدها ونزيل الظل المتوقع 127.
            binary=(self.gmm.apply(bgr)==255).astype('uint8')*255
        else:
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            # نبدأ بأول إطار كي تكون المقارنة الأولى بلا حركة مصطنعة.
            if self.ref is None:
                # تُخزن الخلفية بدقة عشرية حتى لا نفقد الكسور عند التحديث التدريجي.
                self.ref=gray.astype('float32')
            # نحسب الفرق قبل تحديث الخلفية لكي لا يؤثر الإطار في مرجعه الخاص.
            change=cv2.absdiff(gray,cv2.convertScaleAbs(self.ref))
            binary=cv2.threshold(change,self.t,255,cv2.THRESH_BINARY)[1]
            if self.method=='Diff':
                self.ref=gray.astype('float32')
            else:
                # نمزج نسبة ألفا من الصورة الجديدة مع ما تبقى من الخلفية السابقة.
                cv2.accumulateWeighted(gray,self.ref,self.alpha)
        if self.kernel is not None:
            # الفتح يزيل النقاط الصغيرة، ثم يردم الغلق بعض الفجوات داخل الجسم.
            clean=cv2.morphologyEx(binary,cv2.MORPH_OPEN,self.kernel)
            return cv2.morphologyEx(clean,cv2.MORPH_CLOSE,self.kernel)
        return binary
