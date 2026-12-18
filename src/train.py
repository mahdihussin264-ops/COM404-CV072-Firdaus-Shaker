"""إعداد ثلاثة نماذج رئيسية وخمس تجارب مقارنة مستقلة."""

from model import Motion

def variants():
    # Predefined comparisons. No ground truth is used for adaptation.
    # نغيّر معاملاً واحداً في كل تجربة. تكيّف الخلفية يحدث زمنياً ولا يحتاج إلى أقنعة التدريب.
    return {'Diff':Motion('Diff'), 'Average':Motion('Average'),
            'MOG2':Motion('MOG2'), 'MOG2 raw':Motion('MOG2',size=0),
            'MOG2 k5':Motion('MOG2',size=5),'MOG2 v32':Motion('MOG2',var=32),
            'Average a05':Motion('Average',alpha=.05),'Diff t40':Motion('Diff',t=40)}
