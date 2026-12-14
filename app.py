import json
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import streamlit as st

def features(files, net):
    tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406], [.229,.224,.225])])
    result = []
    with torch.inference_mode():
        for p in files:
            with Image.open(p) as im:
                x = tf(im.convert('RGB')).unsqueeze(0)
            x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            a = net.layer2(net.layer1(x))
            b = net.layer3(a)
            a = F.avg_pool2d(a, 3, 1, 1)
            b = F.avg_pool2d(b, 3, 1, 1)
            b = F.interpolate(b, size=a.shape[-2:], mode='bilinear', align_corners=False)
            f = torch.cat([a,b], 1).flatten(2).transpose(1,2)
            result.append(F.adaptive_avg_pool1d(f,512)[0].numpy())
            if len(result) % 20 == 0:
                print('Features', len(result), flush=True)
    return np.stack(result)

def maps(q, bank):
    shape = q.shape
    q = q.reshape(-1, shape[-1])
    bn = np.einsum('ij,ij->i',bank,bank)
    result = []
    for start in range(0,len(q),128):
        a = q[start:start+128]
        d = a @ bank.T
        d *= -2
        d += bn
        v = d.min(1) + np.einsum('ij,ij->i',a,a)
        result.append(np.sqrt(np.maximum(v,0)))
    return np.concatenate(result).reshape(shape[:2])


@st.cache_resource
def load_model():
    with np.load('model.npz', allow_pickle=False) as z:
        bank = z['bank'].astype(np.float32, copy=False)
    report = json.loads(Path('loo_results.json').read_text())
    if report['smoke_run_not_valid'] or bank.shape != (327680, 512):
        raise ValueError('Full model and calibration required')
    threshold = float(report['new_threshold'])
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Invalid threshold')
    torch.set_num_threads(4)
    net = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval()
    return bank, threshold, net

st.title('Automotive Defect Detection')
st.caption('MVTec screw research prototype - not production validated')
if not all(Path(p).is_file() for p in ['model.npz', 'loo_results.json']):
    st.info('Place model.npz and loo_results.json beside app.py.')
    st.stop()
upload = st.file_uploader('Upload a screw image', type=['png','jpg','jpeg'])
if upload is not None:
    bank, threshold, net = load_model()
    im = Image.open(upload).convert('RGB')
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'image.png'
        im.save(path)
        heat = maps(features([path], net), bank)[0]
    score = float(heat.max())
    st.metric('Anomaly score', f'{score:.6f}')
    st.write('Threshold:', threshold)
    if score > threshold:
        st.error('FAIL - anomaly detected')
    else:
        st.success('PASS - no anomaly detected')
    v = np.clip(heat.reshape(32,32) / (2 * threshold), 0, 1)
    mask = Image.fromarray((v * 255).astype('uint8')).resize((256,256))
    a = np.asarray(mask, dtype=np.float32) / 255
    color = np.stack([a, 1-abs(2*a-1), 1-a], -1) * 255
    original = np.asarray(im.resize((256,256)), dtype=np.float32)
    overlay = (0.5 * original + 0.5 * color).astype('uint8')
    st.image([im, overlay], caption=['Input', 'Anomaly heatmap'])
