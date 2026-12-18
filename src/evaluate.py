"""جمع أخطاء البكسلات لكل مقطع وقياس زمن المعالجة لكل طريقة."""

from time import perf_counter
from pathlib import Path
import csv, argparse
import cv2
import numpy as np
from prepare_data import sequence, VIDEOS
from train import variants

def measure(mask,truth):
    # القناع المتوقع ثنائي. في المرجع نعد 255 مقدمة و0 و50 خلفية ونتجاهل 85 و170.
    positive=mask>0
    foreground=truth==255
    tp=np.count_nonzero(positive & foreground)
    fp=np.count_nonzero(positive & ((truth==0)|(truth==50)))
    # نعيد TP ثم FP ثم FN. الأخير هو عدد بكسلات المقدمة التي فاتت الطريقة.
    return np.array([tp,fp,np.count_nonzero(foreground)-tp])

def scores(a,b,c):
    # الدقة الإيجابية والاسترجاع وF1 بالترتيب. نحمي المقامات الصفرية.
    return [a/max(1,a+b),a/max(1,a+c),2*a/max(1,2*a+b+c)]

# نرتب الإطار والمرجع وأقنعة الطرق الرئيسية الثلاث في صف واحد.
def panel(name,idx,frame,gt,masks):
    parts=[]
    for title,im in [(f'{name} {idx}',frame),('Ground truth',gt)]+list(masks.items())[:3]:
        tile=cv2.resize(im,(300,225),interpolation=cv2.INTER_NEAREST)
        if tile.ndim==2:
            tile=cv2.cvtColor(tile,cv2.COLOR_GRAY2BGR)
        card=cv2.copyMakeBorder(tile,40,0,0,0,cv2.BORDER_CONSTANT,value=(69,42,18))
        cv2.putText(card,title,(12,28),0,.75,(255,255,255),2,cv2.LINE_AA)
        parts.append(card)
    return np.hstack(parts)

def test(root,name,quick):
    # ننشئ نماذج جديدة عند الانتقال لفيديو جديد لمنع انتقال الخلفية بين المقاطع.
    models=variants()
    elapsed=dict.fromkeys(models,0.)
    counts={key:np.zeros(3,np.int64) for key in models}
    annotated=0
    maximum=-1
    worst=2
    for idx,bgr,gt in sequence(root,name,quick):
        predictions={}
        for key,model in models.items():
            # نقيس المعالجة والتنظيف دون وقت القراءة والمقارنة مع الحقيقة المرجعية.
            tick=perf_counter()
            predictions[key]=model.apply(bgr)
            elapsed[key]+=perf_counter()-tick
        # بعد التهيئة لا نحسب نقاطاً للإطارات خارج الفترة المعلّمة.
        if gt is None:
            continue
        annotated+=1
        for key,mask in predictions.items():
            counts[key]+=measure(mask,gt)
        area=np.count_nonzero(gt==255)
        # نختار أكبر مساحة مقدمة معلّمة لكل فيديو لتوضيح الفرق بين الأقنعة.
        if area>maximum:
            maximum=area
            best_panel=panel(name,idx,bgr,gt,predictions)
        f=scores(*measure(predictions['MOG2'],gt))[2]
        # نختار أدنى F1 لطريقة MOG2 مع وجود أكثر من مئة بكسل مقدمة.
        if area>100 and f<worst:
            worst=f
            bad_panel=panel(name,idx,bgr,gt,predictions)
            failure=[name,idx,area,f]
    print(name,idx,annotated,flush=True)
    # السرعة هي عدد الإطارات المعالَجة، بما فيها التهيئة، مقسوماً على زمن الطريقة.
    rows=[[name,key,*scores(*counts[key]),idx/elapsed[key],*counts[key],annotated,idx] for key in models]
    return rows,best_panel,bad_panel,failure

# طول عمود F1 نسبة إلى الواحد، وطول عمود السرعة نسبة إلى أسرع طريقة.
def plot(averages):
    graph=np.full((560,1050,3),255,np.uint8)
    for i,(_,key,_,_,f,fps) in enumerate(averages):
        y=96+57*i
        for x,label in [(20,key),(542,f'{f:.3f}'),(926,f'{fps:.1f}')]:
            cv2.putText(graph,label,(x,y),0,.75,(65,40,20),2,cv2.LINE_AA)
        cv2.rectangle(graph,(206,y-20),(206+int(f*315),y),(145,127,18),-1)
        cv2.rectangle(graph,(645,y-20),(645+int(260*fps/max(a[5] for a in averages)),y),(46,112,211),-1)
    for x,title in [(20,'Method'),(206,'Macro F1'),(645,'Mean FPS')]:
        cv2.putText(graph,title,(x,39),0,.86,(65,40,20),2,cv2.LINE_AA)
    cv2.imwrite(str(out/'accuracy_vs_fps.png'),graph)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='data/raw')
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    out=Path('demo_output' if args.quick else 'results')
    out.mkdir(exist_ok=True)
    records,examples,errors,cases=[],[],[],[]
    for video in VIDEOS:
        rows,good,bad,case=test(args.data,video,args.quick)
        records.extend(rows)
        examples.append(good)
        errors.append(bad)
        cases.append(case)
    # نعطي كل فيديو وزناً متساوياً ونحسب متوسط كل مقياس على حدة.
    averages=[['Macro',key,*np.mean([r[2:6] for r in records if r[1]==key],axis=0)] for key in variants()]
    plot(averages)
    for filename,panels in [('example_masks',examples),('failure_masks',errors)]:
        cv2.imwrite(str(out/(filename+'.png')),np.vstack(panels))
    with (out/'per_video_metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('video method precision recall F1 FPS TP FP FN scored processed'.split())
        writer.writerows(records)
        writer.writerows([r+['']*5 for r in averages])
    with (out/'failures.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['video','frame','foreground','MOG2_F1']]+cases)
    for r in averages:
        print(r[1],*[round(float(n),4) for n in r[2:]])
