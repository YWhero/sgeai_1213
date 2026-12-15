"""Refresh official statistics and test the official loader after each prepared batch."""
import json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,'/workspace/hero/training/Isaac-GR00T')
import runpy
from gr00t.data.stats import main as make_stats
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.utils.video_utils import get_frames_by_indices

BASE=Path(__file__).resolve().parent;ROOT=Path('/workspace/hero/training/datasets/sponge_round1')
cfg=runpy.run_path(str(BASE/'galbot_groot_config.py'))['config'];seen={}
def atomic(p,d):
    t=p.with_suffix('.next');t.write_text(json.dumps(d,indent=2));t.replace(p)
while True:
    status=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {}
    if status.get('phase') in ('waiting for accepted clips','finished'):
        for split in ['train','validation']:
            folder=ROOT/split;info=folder/'meta/info.json'
            if not info.exists():continue
            count=json.loads(info.read_text())['total_episodes']
            if count==seen.get(split):continue
            make_stats(folder,EmbodimentTag.NEW_EMBODIMENT)
            loader=LeRobotEpisodeLoader(folder,cfg)
            frame=loader[0]
            for key in ['head','left_wrist','right_wrist']:
                video=folder/f'videos/chunk-000/observation.images.{key}/episode_000000.mp4'
                images=get_frames_by_indices(str(video),[0,132,263],decoder_kwargs={'num_ffmpeg_threads':2})
                assert images.shape[0]==3 and images.dtype.name=='uint8'
            assert len(frame)==264
            seen[split]=count
            atomic(ROOT/(split+'_official_loader_check.json'),dict(passed=True,episodes=count,episode_frames=264,video_frame_indices=[0,132,263],groot_commit='83485ee431d67abd90f3d7032e917df368bef05f'))
            print('OFFICIAL_LOADER_VALIDATED',split,count,flush=True)
        if status.get('phase')=='finished':break
    time.sleep(30)
