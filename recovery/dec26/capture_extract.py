"""Keep observation/action pairs from uninterrupted live extraction attempts."""
from pathlib import Path
import h5py
import cv2
import numpy as np

class Capture:
    def __init__(self,folder,length,method,extra=0):
        self.path=Path(folder)/'extraction.partial.h5'
        self.length=length;self.extra=extra;capacity=length+extra
        self.h=h5py.File(self.path,'x')
        self.h.attrs.update(method=method,length=length,control_hz=50,
            timing='observation before command; images RGB JPEG',status='pending physical review')
        for name,width in [('joint_pos',77),('gripper_pos',2),('eef_pos',6),('eef_quat',8),('actions',19),('reference_actions',19)]:
            self.h.create_dataset(name,(capacity,width),'f4',maxshape=(capacity,width))
        self.h.create_dataset('reference_frame',(capacity,),dtype='i4',maxshape=(capacity,))
        self.h.create_dataset('teacher_mask',(capacity,),dtype='u1',maxshape=(capacity,))
        self.h.attrs['teacher_mask_codes']='0 student/ordinary rollout, 1 transition toward expert, 2 expert corrective command'
        self.h.create_dataset('proposal_actions',(capacity,19),'f4',maxshape=(capacity,19))
        for camera in ('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb'):
            self.h.create_dataset(camera,(capacity,),maxshape=(capacity,),dtype=h5py.vlen_dtype(np.dtype('uint8')))
        self.n=0

    def add(self,obs,cmd,ref,proposal=None,teacher=0,frame=None):
        frame=self.n if frame is None else frame
        self.h['reference_frame'][self.n]=frame
        for name in ('joint_pos','gripper_pos','eef_pos','eef_quat'):
            self.h[name][self.n]=obs[name].ravel()
        for camera in ('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb'):
            rgb=obs[camera].reshape(obs[camera].shape[-3:])
            ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,92])
            if not ok:raise RuntimeError('camera encoding failed')
            self.h[camera][self.n]=encoded.ravel()
        self.h['actions'][self.n]=cmd;self.h['reference_actions'][self.n]=ref
        self.h['proposal_actions'][self.n]=cmd if proposal is None else proposal
        self.h['teacher_mask'][self.n]=teacher;self.n+=1
        if frame==self.length-1:
            if self.extra:
                for ds in self.h.values():ds.resize(self.n,axis=0)
            self.h.attrs['written']=self.n
            self.h.close()
            self.path.replace(self.path.with_name('extraction.h5'))
