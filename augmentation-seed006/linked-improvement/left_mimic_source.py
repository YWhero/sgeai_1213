"""Official pinned Mimic core for an arbitrary right-arm source interval."""
import asyncio
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path('/workspace/hero/augmentation/seed006_pilot/official-mimic')))
from adapter import matrices,GalbotMimicSource,MimicEnvCfg,SubTaskConfig,EpisodeData,DataGenInfoPool,DataGenerator


class LeftMimicSkillSource(GalbotMimicSource):
    def __init__(self,g,start,end,object_path=None,reference_pose=None):
        self.device='cpu';self.cfg=MimicEnvCfg();self.count=end-start
        self.cfg.datagen_config.generation_select_src_per_arm=False
        self.cfg.subtask_configs={'left':[SubTaskConfig(object_ref='anchor',subtask_term_signal=None,
            selection_strategy='nearest_neighbor_object',selection_strategy_kwargs={'nn_k':1},action_noise=0.)]}
        commands=g['actions'][start:end]
        roots=matrices(g['pre_action_states/articulation/robot/root_pose'][start:end])
        world=roots@matrices(commands[:,:7])
        actual=matrices(np.concatenate([g['obs/eef_pos'][start:end,0],g['obs/eef_quat'][start:end,0]],axis=1))
        objects=matrices(g['pre_action_states/'+object_path+'/root_pose'][start:end]) if reference_pose is None else np.repeat(reference_pose[None],self.count,axis=0)
        self.reference_targets=world;self.reference_object=objects[0]
        tensor=lambda x:torch.as_tensor(x,dtype=torch.float64)
        episode=EpisodeData()
        episode.data={'actions':tensor(commands),'obs':{'datagen_info':{'eef_pose':{'left':tensor(actual)},
            'object_pose':{'anchor':tensor(objects)},'target_eef_pose':{'left':tensor(world)},'subtask_term_signals':{}}}}
        self.pool=DataGenInfoPool(self,self.cfg,'cpu');asyncio.run(self.pool.add_episode(episode))
        self.generator=DataGenerator(self,src_demo_datagen_info_pool=self.pool)

    def get_object_poses(self,env_ids):
        return {'anchor':torch.as_tensor(self.current_object[None],dtype=torch.float64)}

    def transform(self,current_object,current_hand):
        self.current_object=current_object;self.current_hand=current_hand
        bounds=self.generator.randomize_subtask_boundaries()
        trajectory=self.generator.generate_eef_subtask_trajectory(0,'left',0,bounds,{}, {'left':None})
        poses=np.stack([trajectory[i].pose.cpu().numpy() for i in range(1,len(trajectory))])
        assert poses.shape==(self.count,4,4)
        np.testing.assert_allclose(poses,current_object@np.linalg.inv(self.reference_object)@self.reference_targets,atol=1e-9)
        return poses

    def actions_to_gripper_actions(self,actions):
        return {'left':actions[:,14:15]}
