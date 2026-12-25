"""Continue the 2k model with fixed-source validation, optimizer recovery and bounded retention."""
import json
import math
import os
from pathlib import Path
import random
import runpy
import shutil
import sys

import numpy as np
import torch
from transformers import TrainerCallback
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.types import EmbodimentTag, MessageType
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.model.base.model_pipeline import ModelPipeline
from galbot24 import config as modalities

ROOT = Path("/workspace/hero/training")
GROUP = os.environ["HERO_GROUP"]
SKILLS = {"sponge":["pick_sponge","set_down_sponge"],"wipe":["wipe_floor","wipe_left_back_right","wipe_front"]}[GROUP]
OUT = ROOT/"long"/GROUP
ORIGIN = ROOT/"runs"/(GROUP+"-full")/"checkpoint-2000"
OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT/"retained.json"

def write(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(tmp,path)

def retain(slot, directory, row):
    dest=OUT/("step-"+str(row["step"]))
    dest.mkdir(exist_ok=True)
    for name in ("config.json","processor_config.json","statistics.json","model.safetensors.index.json","embodiment_id.json"):
        if not (dest/name).exists():
            os.link(directory/name,dest/name)
    weights=json.loads((dest/"model.safetensors.index.json").read_text())["weight_map"]
    for name in set(weights.values()):
        if not (dest/name).exists():
            os.link(directory/name,dest/name)
    write(dest/"validation.json",row)
    tmp=OUT/(slot+".new")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(dest.name)
    os.replace(tmp,OUT/slot)

class Validate(TrainerCallback):
    def __init__(self,trainer,proc):
        self.trainer=trainer
        self.samples=[]
        proc.eval()
        try:
            for skill in SKILLS:
                base=ROOT/"snapshots"/skill
                rows=json.loads((base/"validation.json").read_text())
                occupied={r["sha256"] for r in json.loads((base/"train.json").read_text())}
                sources={r["sha256"] for r in rows}
                assert len(sources)==5 and not sources.intersection(occupied)
                stats=base/"validation/meta/stats.json"
                if not stats.exists():stats.symlink_to(base/"train/meta/stats.json")
                loader=LeRobotEpisodeLoader(base/"validation",modalities)
                for sha in sorted(sources):
                    windows=[]
                    for r in rows:
                        if r["sha256"]!=sha:continue
                        ep=loader.load_episode(r["episode_index"],select_frames=lambda n:np.unique(np.linspace(0,max(0,n-24),5).astype(int)))
                        for t in np.unique(np.linspace(0,len(ep)-24,5).astype(int)):
                            if t<0:continue
                            step=extract_step_data(ep,int(t),modalities,EmbodimentTag.NEW_EMBODIMENT)
                            features=proc([{"type":MessageType.EPISODE_STEP.value,"content":step}])
                            windows.append(trainer.data_collator([features]))
                    if not windows:raise ValueError("empty validation source "+sha)
                    self.samples.append((skill,windows))
        finally:proc.train()
        self.history=json.loads(STATE.read_text()) if STATE.exists() else {"history":[]}

    def evaluate(self,model,step):
        py_state=random.getstate()
        np_state=np.random.get_state()
        was_training=model.training
        scores={s:[] for s in SKILLS}
        try:
            model.eval()
            with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.autocast("cuda",dtype=torch.bfloat16):
                torch.manual_seed(71021)
                random.seed(71021)
                np.random.seed(71021)
                for skill,windows in self.samples:
                    values=[]
                    for batch in windows:
                        inputs=self.trainer._prepare_inputs(batch)
                        values.append(float(model(**inputs)["loss"].item()))
                    scores[skill].append(float(np.mean(values)))
        finally:
            model.train(was_training)
            random.setstate(py_state)
            np.random.set_state(np_state)
        by_skill={s:float(np.mean(v)) for s,v in scores.items()}
        loss=float(np.mean(list(by_skill.values())))
        if not math.isfinite(loss):raise ValueError("nonfinite held-out loss")
        return dict(step=step,eval_loss=loss,by_skill=by_skill)

    def register(self,model,step,path):
        rows=self.history["history"]
        if rows and rows[-1]["step"]==step:return
        record=self.evaluate(model,step)
        best=min((r["eval_loss"] for r in rows),default=math.inf)
        retain("latest",path,record)
        if record["eval_loss"]<best:retain("best_validation",path,record)
        rows.append(record)
        anchor=self.history.get("anchor")
        if anchor is None or record["eval_loss"] < anchor["eval_loss"]*.995:
            self.history["anchor"]=record
        self.history["stop"]=step>=150000 or (step>=12000 and step-self.history["anchor"]["step"]>=8000)
        write(STATE,self.history)
        active={(OUT/s).resolve() for s in ("latest","best_validation")}
        for old in OUT.glob("step-[0-9]*"):
            if old not in active and old.is_dir() and not old.is_symlink():shutil.rmtree(old)
        print("VALIDATION",GROUP,json.dumps(record),flush=True)

    def on_train_begin(self,args,state,control,model=None,**kwargs):
        local=state.global_step
        directory=OUT/f"checkpoint-{local}" if local else ORIGIN
        self.register(model,local+2000,directory)
        self.boundary=local+4000

    def on_save(self,args,state,control,model=None,**kwargs):
        self.register(model,state.global_step+2000,OUT/f"checkpoint-{state.global_step}")
        if self.history["stop"] or state.global_step>=self.boundary:
            control.should_training_stop=True
        return control

original_processor=ModelPipeline.return_processor
def capture(self):
    global processor
    processor=original_processor(self)
    return processor
ModelPipeline.return_processor=capture
original_train=Gr00tTrainer.train
def train(self,*args,**kwargs):
    self.add_callback(Validate(self,processor))
    return original_train(self,*args,**kwargs)
Gr00tTrainer.train=train
original_save=Gr00tTrainer.save_model
def save_numbered(self,output_dir=None,*args,**kwargs):
    # The run loop saves an additional root copy on every 4k group switch.
    # The final numbered checkpoint already includes model and optimizer state.
    if output_dir is None and (OUT/f"checkpoint-{self.state.global_step}"/"optimizer.pt").exists():
        return
    return original_save(self,output_dir,*args,**kwargs)
Gr00tTrainer.save_model=save_numbered
if __name__=="__main__":
    sys.argv=[str(ROOT/"launch24.py"),"--base-model-path",str(ORIGIN),"--dataset-path",
              os.pathsep.join(str(ROOT/"snapshots"/s/"train") for s in SKILLS),"--embodiment-tag","new_embodiment",
              "--modality-config-path",str(ROOT/"galbot24.py"),"--output-dir",str(OUT),
              "--num-gpus","1","--global-batch-size","2","--gradient-accumulation-steps","2","--max-steps","148000",
              "--save-steps","1000","--save-total-limit","1","--no-save-only-model",
              "--warmup-ratio","0.001","--dataloader-num-workers","2","--shard-size","256",
              "--num-shards-per-epoch","100","--episode-sampling-rate","1.0","--no-use-wandb"]
    if any(OUT.glob("checkpoint-*/optimizer.pt")):sys.argv.append("--resume-from-checkpoint")
    runpy.run_path(str(ROOT/"launch24.py"),run_name="__main__")
