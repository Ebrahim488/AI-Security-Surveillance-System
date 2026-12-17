"""GPU-only YOLO11s fine-tuning. Run inside .train, one target per process."""
import os,sys,json,csv,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'.cache/full'
os.environ.update(YOLO_CONFIG_DIR=str(BASE/'config'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',OMP_NUM_THREADS='2',YOLO_VERBOSE='false')
sys.path.insert(0,str(BASE/'libs'))
import torch,cv2,numpy as np
from ultralytics import YOLO
cv2.setNumThreads(0)
torch.set_num_threads(2)
def check(trainer):
    weights=list(trainer.model.named_parameters())
    assert next(trainer.model.parameters()).is_cuda
    frozen=[n for n,p in weights if not p.requires_grad]
    assert not [n for n in frozen if '.dfl.' not in n],frozen
    print('TRAINABLE',sum(p.numel() for n,p in weights if p.requires_grad),'fixed',frozen,flush=True)
    trainer.initial_conv=weights[0][1].detach().float().cpu().clone()
def epoch(trainer):
    change=(next(trainer.model.parameters()).detach().float().cpu()-trainer.initial_conv).abs().max().item()
    assert np.isfinite(change) and change>0
    print('EPOCH',trainer.epoch+1,'max backbone change',change,'validation',trainer.metrics,flush=True)
def train(name,epochs,batch):
    assert torch.cuda.is_available()
    print('GPU',torch.cuda.get_device_name(0),torch.__version__,torch.version.cuda,flush=True)
    model=YOLO(str(BASE/'yolo11s.pt'))
    model.add_callback('on_train_start',check)
    model.add_callback('on_fit_epoch_end',epoch)
    model.train(data=str(BASE/name/'data.yaml'),epochs=epochs,device=0,batch=batch,imgsz=640,workers=0,
                freeze=0,optimizer='AdamW',lr0=.001,amp='fp16',warmup_epochs=1,cache=False,seed=417,
                plots=False,save=True,patience=5,close_mosaic=2,project=str(BASE/'runs'),name=name,exist_ok=True)
    path=Path(model.trainer.best)
    assert path.exists()
    print('BEST',path,flush=True)
    results=YOLO(str(path)).val(data=str(BASE/name/'data.yaml'),split='test',device=0,batch=batch,imgsz=640,
              workers=0,plots=False,project=str(BASE/'runs'),name=name+'_test',exist_ok=True)
    (BASE/(name+'_val.json')).write_text(json.dumps({k:float(v) for k,v in results.results_dict.items()}))
    print('HELDOUT',results.results_dict,flush=True)
if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
