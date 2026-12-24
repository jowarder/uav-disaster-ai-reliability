from pathlib import Path
import os
os.environ["HF_HUB_OFFLINE"]="1"
import torch
import torch.nn.functional as F

NAMES=['SegFormer-B2','U-Net','DeepLabV3+']
def model(name,classes=11):
    if name==NAMES[0]:
        from transformers import SegformerForImageClassification,SegformerForSemanticSegmentation
        classifier=SegformerForImageClassification.from_pretrained('weights/mit-b2',local_files_only=True)
        config=classifier.config
        config.num_labels=classes
        net=SegformerForSemanticSegmentation(config)
        net.segformer.load_state_dict(classifier.segformer.state_dict(),strict=True)
    else:
        import segmentation_models_pytorch as smp
        cls={NAMES[1]:smp.Unet,NAMES[2]:smp.DeepLabV3Plus}[name]
        net=cls(encoder_name='resnet50',encoder_weights=None,classes=classes)
        d=torch.load('weights/resnet50-11ad3fa6.pth',weights_only=True,map_location='cpu')
        net.encoder.load_state_dict(d,strict=True)
    return net.cuda()

def infer(net,x):
    out=net(x)
    if hasattr(out,'logits'):
        out=F.interpolate(out.logits.float(),size=x.shape[-2:],mode='bilinear',align_corners=False)
    return out.float()

if __name__=='__main__':
    import time
    for name in NAMES:
        net=model(name)
        x=torch.randn(4,3,512,512,device='cuda')
        torch.cuda.reset_peak_memory_stats()
        for i in range(5):
            if i==2:
                torch.cuda.synchronize()
                start=time.time()
            net.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=infer(net,x)
            y.square().mean().backward()
        torch.cuda.synchronize()
        print(name,y.shape,round((time.time()-start)/3,3),'seconds/step',torch.cuda.max_memory_allocated()/1e9,'GB',flush=True)
        del net,x,y
