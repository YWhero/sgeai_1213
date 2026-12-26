"""A separate low-LR 15k->15.5k probe. Never change production retention."""
import json
import os
from pathlib import Path
import runpy
import sys

os.environ["HERO_GROUP"]="sponge"
import long_train as core

root=core.ROOT
core.ORIGIN=root/"idle-source/latest"
core.OUT=root/"idle/sponge-15500"
core.OUT.mkdir(parents=True,exist_ok=True)
core.STATE=core.OUT/"retained.json"
assert json.loads((core.ORIGIN/"validation.json").read_text())["step"]==15000

def start(self,args,state,control,model=None,**kwargs):
    self.register(model,15000,core.ORIGIN)
    self.boundary=500

def finish(self,args,state,control,model=None,**kwargs):
    self.register(model,15000+state.global_step,core.OUT/f"checkpoint-{state.global_step}")
    return control

core.Validate.on_train_begin=start
core.Validate.on_save=finish
# HF requests a redundant copy of the final model after saving the numbered checkpoint.
def save(self,output_dir=None,*args,**kwargs):
    if output_dir is None and (core.OUT/"checkpoint-500/model.safetensors.index.json").exists():return
    return core.original_save(self,output_dir,*args,**kwargs)
core.Gr00tTrainer.save_model=save
sys.argv=[str(root/"launch24.py"),"--base-model-path",str(core.ORIGIN),
          "--dataset-path",os.pathsep.join(str(root/"snapshots"/s/"train") for s in core.SKILLS),
          "--embodiment-tag","new_embodiment","--modality-config-path",str(root/"galbot24.py"),
          "--output-dir",str(core.OUT),"--num-gpus","1","--max-steps","500","--save-steps","500",
          "--save-total-limit","1","--save-only-model","--learning-rate","0.00001","--warmup-ratio","0.02",
          "--global-batch-size","2","--gradient-accumulation-steps","2","--dataloader-num-workers","2",
          "--shard-size","256","--num-shards-per-epoch","100","--episode-sampling-rate","1.0","--no-use-wandb"]
runpy.run_path(str(root/"launch24.py"),run_name="__main__")
records=json.loads(core.STATE.read_text())["history"]
assert records[-1]["step"]==15500
core.write(core.OUT/"comparison.json",dict(baseline_15000=records[0],probe_15500=records[-1],
    best_7000=json.loads((root/"models/sponge-best-7000/latest/validation.json").read_text())))
