"""Initial absolute-EEF baseline: input uses only official robot observations."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig,ActionFormat,ActionRepresentation,ActionType,ModalityConfig
config={
    'video':ModalityConfig(delta_indices=[0],modality_keys=['head','left_wrist','right_wrist']),
    'state':ModalityConfig(delta_indices=[0],modality_keys=['left_arm','right_arm','left_gripper','right_gripper']),
    'action':ModalityConfig(delta_indices=list(range(24)),modality_keys=['left_arm','right_arm','left_gripper','right_gripper'],action_configs=[
        ActionConfig(rep=ActionRepresentation.ABSOLUTE,type=ActionType.EEF,format=ActionFormat.XYZ_ROTVEC),
        ActionConfig(rep=ActionRepresentation.ABSOLUTE,type=ActionType.EEF,format=ActionFormat.XYZ_ROTVEC),
        ActionConfig(rep=ActionRepresentation.ABSOLUTE,type=ActionType.NON_EEF,format=ActionFormat.DEFAULT),
        ActionConfig(rep=ActionRepresentation.ABSOLUTE,type=ActionType.NON_EEF,format=ActionFormat.DEFAULT)]),
    'language':ModalityConfig(delta_indices=[0],modality_keys=['annotation.human.task_description'])
}
register_modality_config(config,embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
