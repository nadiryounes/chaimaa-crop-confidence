"""Selected ENSET06 neural-network components, extracted for inspection.
Requires the historically recorded PyTorch/torchvision/OpenCV stack.
Construct with initialize=False to avoid requesting pretrained weights.
No study-specific data, checkpoints or training run orchestration is included.
"""
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from crop_rules import require
FOCAL_ALPHA = .25
FOCAL_GAMMA = 2.0

class FocalLoss(nn.Module):
    def __init__(self, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, pos_weight=None):
        super().__init__()
        self.alpha, self.gamma, self.pos_weight = alpha, gamma, pos_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets.float(), pos_weight=self.pos_weight, reduction='none')
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        return (self.alpha * (1 - pt) ** self.gamma * bce).mean()

def crop_breast_region(img_uint8):
    _, thresh = cv2.threshold(img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return img_uint8
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < 50 or h < 50: return img_uint8
    m = int(0.02 * max(w, h))
    x, y = max(0, x - m), max(0, y - m)
    w = min(img_uint8.shape[1] - x, w + 2 * m)
    h = min(img_uint8.shape[0] - y, h + 2 * m)
    return img_uint8[y:y + h, x:x + w]

def to_tensor(img_2d, size, clahe_clip=2.0):
    """float [0,1] ou [0,255] → tensor normalisé ImageNet."""
    arr = img_2d if img_2d.max() > 1.5 else img_2d * 255
    u8 = arr.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    img_c = clahe.apply(u8)
    img_rgb = np.stack([img_c] * 3, axis=-1)
    img_res = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(img_res.transpose(2, 0, 1)).float() / 255.0

class DualModel(nn.Module):
    def __init__(self,initialize):
        super().__init__();weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if initialize else None
        self.gb=models.convnext_tiny(weights=weights);self.gb.classifier[2]=nn.Identity()
        self.lb=models.convnext_tiny(weights=weights);self.lb.classifier[2]=nn.Identity()
        self.fusion=nn.Sequential(nn.Linear(1536,512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
    def forward(self,xg,xl,band):
        return self.fusion(torch.cat([self.gb(xg),self.lb(xl),band],dim=1)).squeeze(1)


def add_band_inputs(model):
    """The widening operation from init_model; run after constructing DualModel."""
    old=model.fusion[0]
    with torch.random.fork_rng(devices=[]):
        new=nn.Linear(1539,512)
    with torch.no_grad():
        new.weight[:,:1536].copy_(old.weight)
        new.weight[:,1536:].zero_()
        new.bias.copy_(old.bias)
    model.fusion[0]=new
    return model

def tta(model,batches,device):
    model.eval()
    scores=[]
    mean=torch.tensor([.485,.456,.406],device=device).view(1,3,1,1)
    std=torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)
    with torch.no_grad():
        for xs,_ in batches:
            g,l,band=[x.to(device) for x in xs]
            vals=[]
            for dims in (None,[3],[2],[2,3]):
                im=[(torch.flip(torch.clamp(x*std+mean,0,1),dims)-mean)/std if dims else x for x in (g,l)]
                z=model(*im,band)
                require(torch.isfinite(z).all(),'TTA_non_finie')
                vals.append(z.sigmoid())
            scores.extend(torch.stack(vals).mean(0).cpu().tolist())
    return scores
