# Moving-object detection: background subtraction methods

**فردوس شاكر محمود مهدي** · CV-072 · Evening study · COM404 · L10  /  L12

For a fixed camera, separate moving objects from the scene while controlling false alarms. Compare pixel precision, recall and F1 against the processing speed each method can sustain.

## Data and protocol

CDnet 2014 baseline supplies highway, office, pedestrians and PETS2006. The models process 6,049 frames in order, including warm-up. Only 4,413 frames in the temporal ROIs are scored. Each video starts with a fresh model.

https://changedetection.net/dataset2014/

سكربت التحميل يفك baseline.zip في data/raw. داخل كل مجلد لازم توجد input وgroundtruth وROI.bmp وtemporalROI.txt. لا تغيّر ترتيب الإطارات ولا تبدأ من أول إطار معلّم مباشرة.

## Run from a clean clone

Use 64-bit Python 3.12.  Run these commands in Windows PowerShell.

```powershell
git clone https://github.com/mahdihussin264-ops/COM404-CV072-Firdaus-Shaker.git
cd COM404-CV072-Firdaus-Shaker
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe data/download_cdnet.py
```

Once data preparation finishes, continue from the same directory.

```powershell
.venv\Scripts\python.exe src/check.py
.venv\Scripts\python.exe src/evaluate.py --quick
.venv\Scripts\python.exe src/evaluate.py
```

On macOS or Linux use python3.12 and .venv/bin/python. Use --data PATH with evaluate.py to point at an existing extracted dataset. On Windows, DEMO.cmd writes to demo_output. FULL.cmd runs the complete experiment and refreshes results. Rerunning can change timings. The PDF and this table document the supplied run and remain unchanged.

## Method

1. Decode frames in order. Limit scoring to the spatial ROI. Count 255 as foreground and 0 or 50 as background. Ignore 85 and 170.
2. Threshold the absolute grayscale difference from the previous frame at 25. Compare with the running background using the same threshold.
3. Update the running average after prediction with alpha = 0.02. Compare against alpha = 0.05 and a difference threshold of 40.
4. Apply colour MOG2 with history 500, variance threshold 16 and shadow detection. Retain only 255 to remove predicted shadows.
5. Open and close masks with a 3 x 3 ellipse. Also run MOG2 without cleanup, with a 5 x 5 ellipse and with variance threshold 32 separately.
6. Pool pixel counts per video. Average the four video scores equally. Time model processing and cleanup with one OpenCV thread, excluding input and scoring.

## Results

| Sequence | Method | Precision | Recall | F1 | FPS |
| --- | --- | --- | --- | --- | --- |
| highway | Diff | 0.856 | 0.286 | 0.429 | 3754.8 |
| highway | Average | 0.624 | 0.781 | 0.694 | 4965.8 |
| highway | MOG2 | 0.763 | 0.734 | 0.748 | 330.7 |
| office | Diff | 0.907 | 0.014 | 0.027 | 3382.4 |
| office | Average | 0.548 | 0.327 | 0.410 | 4354.8 |
| office | MOG2 | 0.510 | 0.253 | 0.338 | 371.5 |
| pedestrians | Diff | 0.737 | 0.302 | 0.429 | 3156.8 |
| pedestrians | Average | 0.821 | 0.912 | 0.864 | 4065.9 |
| pedestrians | MOG2 | 0.844 | 0.874 | 0.859 | 375.0 |
| PETS2006 | Diff | 0.675 | 0.108 | 0.187 | 659.3 |
| PETS2006 | Average | 0.587 | 0.645 | 0.614 | 896.2 |
| PETS2006 | MOG2 | 0.951 | 0.700 | 0.807 | 66.7 |
| Macro | Diff | 0.794 | 0.178 | 0.268 | 2738.3 |
| Macro | Average | 0.645 | 0.666 | 0.645 | 3570.7 |
| Macro | MOG2 | 0.767 | 0.640 | 0.688 | 286.0 |
| Macro | MOG2 raw | 0.694 | 0.661 | 0.665 | 299.7 |
| Macro | MOG2 k5 | 0.798 | 0.591 | 0.667 | 276.1 |
| Macro | MOG2 v32 | 0.857 | 0.586 | 0.682 | 287.8 |
| Macro | Average a05 | 0.543 | 0.606 | 0.537 | 3192.1 |
| Macro | Diff t40 | 0.781 | 0.112 | 0.185 | 2817.7 |

![From left to right, the frame, reference mask and three predictions. Each row uses the frame with the largest annotated foreground area.](results/example_masks.png)

MOG2 scored 0.688 mean F1 at 286 FPS. Cleanup increased precision from 0.694 to 0.767 while reducing recall from 0.661 to 0.640. Frame differences missed stationary interiors. In office frame 1631, MOG2 scored only 0.003 F1 despite 6,522 foreground pixels. The nearly empty mask is consistent with a stationary person being absorbed into the background.

All four scenes use fixed cameras. Test a slower update rate for persistent foreground on a separate sequence before changing the operating point.

[accuracy_vs_fps](results/accuracy_vs_fps.png) · [failure_masks](results/failure_masks.png)

## Report and attribution

[Two-page PDF](report/report.pdf)

Wang et al., CDnet 2014: An Expanded Change Detection Benchmark Dataset, CVPR Workshops. Software: OpenCV and NumPy. FPS depends on the device.

[Baseline archive](https://changedetection.net/static/dataset/baseline.zip). Method timings exclude disk reads and scoring.

The COM404 assignment and lecture roadmap informed the experiment. No third-party project source was imported. OpenAI ChatGPT (Codex) assisted with implementation, testing, analysis and report drafting. Review the scripts and reproduce the experiment before presenting.
