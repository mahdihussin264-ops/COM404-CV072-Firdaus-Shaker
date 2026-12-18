"""تجهيز فئة baseline من CDnet 2014 فقط."""

from urllib.request import urlretrieve
from pathlib import Path
from zipfile import ZipFile

folder=Path(__file__).parent/'raw'
folder.mkdir(exist_ok=True)
archive=folder/'baseline.zip'
# إذا وضعت الأرشيف في المجلد المطلوب يدوياً نتجاوز التنزيل.
if not archive.exists():
    urlretrieve('https://changedetection.net/static/dataset/baseline.zip',archive)
# نحافظ على التسلسل الأصلي وأسماء الإطارات والأقنعة عند فك الضغط.
with ZipFile(archive) as z:
    z.extractall(folder)
print('Extracted to',folder)
