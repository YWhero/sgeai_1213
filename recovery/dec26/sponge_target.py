"""Retarget the seed pick from a stationary head RGB view at the sponge dock."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def outline(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb).squeeze(), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (70, 16, 65), (96, 255, 255))
    mask[:100] = 0
    mask[440:] = 0
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(c)
        if 9 <= w <= 70 and 5 <= h <= 48 and 32 <= cv2.contourArea(c) <= 1600:
            pts = cv2.convexHull(c)[:, 0].astype(np.float32)
            moments = cv2.moments(pts)
            center = np.array([moments['m10'], moments['m01']]) / moments['m00']
            return center, pts
    raise ValueError('sponge outline not visible')


def project(h, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), h)[:, 0]


def wrist_center(rgb):
    hsv=cv2.cvtColor(np.asarray(rgb).squeeze(),cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,(71,16,65),(97,255,255))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    if n<2:return None
    j=1+np.argmax(stats[1:,4])
    return centers[j] if 200<stats[j,4]<18000 else None


def wrist_align(cli,pb,tr,command,target_uv):
    """Estimate the local pixel/planar command Jacobian with the gripper open above the table."""
    from carry import send
    if command[15]<=0:raise ValueError('visual alignment requires an open gripper')
    def sample(delta):
        nonlocal tr
        cmd=command.copy()
        cmd[7:9]+=delta
        cmd[16:]=0
        pts=[]
        for i in range(22):
            tr=send(cli,pb,tr,cmd)
            if i>=18:
                rgb=np.frombuffer(tr.observations[0].right_hand_camera_rgb,np.uint8).reshape(224,224,3)
                uv=wrist_center(rgb)
                if uv is not None:pts.append(uv)
        return np.median(pts,axis=0) if len(pts)>=3 else None
    shift=np.zeros(2)
    uv=sample(shift)
    if uv is None or np.linalg.norm(uv-target_uv)<5:return tr,shift
    ex=sample([.006,0])
    ey=sample([0,.006])
    uv=sample(shift)
    if any(p is None for p in (ex,ey,uv)):return tr,shift
    jac=np.column_stack([ex-uv,ey-uv])/.006
    if np.linalg.cond(jac)>12 or np.linalg.svd(jac,compute_uv=False)[-1]<150:return tr,shift
    norm=np.linalg.norm(uv-target_uv)
    for _ in range(3):
        move=np.linalg.solve(jac,target_uv-uv)
        nxt=shift+move*min(1.,.018/max(1e-6,np.linalg.norm(move)))
        if np.linalg.norm(nxt)>.038:break
        test=sample(nxt)
        if test is None or np.linalg.norm(test-target_uv)>=norm:
            sample(shift)
            break
        shift,uv,norm=nxt,test,np.linalg.norm(test-target_uv)
        if norm<5:break
    print(json.dumps(dict(wrist_servo_shift_mm=(shift*1000).tolist(),remaining_image_error_px=float(norm))),flush=True)
    return tr,shift


def pose(rgb, h):
    center, hull = outline(rgb)
    corners = cv2.boxPoints(cv2.minAreaRect(project(h, hull).astype(np.float32)))
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    long = edges[np.argmax(lengths)]
    return project(h, [center])[0], np.arctan2(long[1], long[0]), max(lengths)/max(min(lengths), .0001)


def calibrate(root):
    import h5py
    with h5py.File(root/'training/seed/demo.h5') as f:
        d = f['data/demo_0']
        image = d['obs/first_person_camera_rgb']
        table = d['pre_action_states/rigid_object/spongebody/root_pose']
        rows = []
        for t in range(80, 5940, 16):
            try:
                center, _ = outline(image[t])
            except ValueError:
                continue
            base = d['diagnostics/base_pose'][t]
            sponge = np.asarray(table[t]).reshape(-1)[:3]
            local = Rotation.from_quat(base[3:]).inv().apply(sponge-base[:3])[:2]
            rows.append((t, center, local))
        times, uv, xy = map(np.asarray, zip(*rows))
        train = times//48 % 4 != 0
        h, inliers = cv2.findHomography(uv[train], xy[train], cv2.RANSAC, .010)
        error = np.linalg.norm(project(h, uv)-xy, axis=1)
        local = (~train) & (np.linalg.norm(uv-uv[-1], axis=1)<110)
        if sum(local)<4 or np.median(error[local])>.012:
            raise ValueError(f'local calibration error: {error[local]}')
        pos, angle, ratio = pose(image[5935], h)
        grips=d['actions'][5935:6199,15]
        close=5936+int(np.flatnonzero((grips[:-1]>0)&(grips[1:]<0))[0])
        cfg = dict(h=h.tolist(), center=pos.tolist(), angle=float(angle), aspect=float(ratio),donor_grasp=d['actions'][close].tolist(),
                   heldout_nearby=int(sum(local)), median_mm=float(1000*np.median(error[local])),
                   p90_mm=float(1000*np.percentile(error[local], 90)))
        print(json.dumps(cfg), flush=True)
        (root/'training/seed/sponge-camera.json').write_text(json.dumps(cfg))


class SpongeTarget:
    def __init__(self, cfg, rgb, verbose=True):
        self.origin = np.array(cfg['center'])
        actual, angle, aspect = pose(rgb, np.array(cfg['h']))
        self.delta = actual-self.origin
        self.center_local=actual
        if np.linalg.norm(self.delta)>.145:
            raise ValueError(f'sponge localization out of reach {self.delta}')
        # A rectangular sponge can be grasped from either side of its long axis.
        self.turn = ((angle-cfg['angle']+np.pi/2) % np.pi-np.pi/2
                     if min(aspect,cfg['aspect'])>1.25 else 0.)
        if verbose:
            print(json.dumps(dict(sponge_shift_mm=(1000*self.delta).tolist(),
                                  sponge_yaw_deg=float(np.rad2deg(self.turn)), aspect=float(aspect))),flush=True)

    def action(self, cmd, frame, length):
        # Ramp before descent and return to the donor transport pose after lifting.
        a = np.clip(min(frame/60., (length-1-frame)/48.), 0., 1.)
        weight = a*a*(3-2*a)
        rot = Rotation.from_euler('z', weight*self.turn)
        pivot = np.r_[self.origin, cmd[9]]
        cmd[7:10] = pivot+rot.apply(cmd[7:10]-pivot)+np.r_[weight*self.delta,0.]
        cmd[10:14] = (rot*Rotation.from_quat(cmd[10:14])).as_quat()
        return cmd


class SpongeViews:
    """Fuse unobstructed views on the approach, including when a wrist later hides the object."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.views=[]

    def add(self,rgb,base):
        xy,yaw=base
        try: pos,angle,aspect=pose(rgb,np.array(self.cfg['h']))
        except ValueError:return
        c,s=np.cos(yaw),np.sin(yaw)
        world=xy+np.array([[c,-s],[s,c]])@pos
        # The two trays bracket the sponge in this task. Reject distant color matches.
        if np.linalg.norm(world-[.37,-.50])<.16:
            self.views.append((world,yaw+angle,aspect))

    def target(self,rgb,base):
        self.add(rgb,base)
        if len(self.views)<3:return SpongeTarget(self.cfg,rgb)
        xy,yaw=base
        pts=np.array([v[0] for v in self.views])
        median=np.median(pts,axis=0)
        keep=np.linalg.norm(pts-median,axis=1)<.022
        if sum(keep)<3:return SpongeTarget(self.cfg,rgb)
        pos=np.median(pts[keep],axis=0)-xy
        c,s=np.cos(yaw),np.sin(yaw)
        local=np.array([[c,s],[-s,c]])@pos
        angles=np.array([v[1] for v in self.views])[keep]
        aspects=np.array([v[2] for v in self.views])[keep]
        axes=np.exp(2j*angles[aspects>1.35])
        axis=np.mean(axes) if len(axes) else 0j
        turn=(np.angle(axis)/2-yaw-self.cfg['angle']+np.pi/2)%np.pi-np.pi/2
        target=object.__new__(SpongeTarget)
        target.origin=np.asarray(self.cfg['center'])
        target.delta=local-target.origin
        target.center_local=local
        target.turn=turn if abs(axis)>.9 else 0.
        if np.linalg.norm(target.delta)>.15:raise ValueError('fused sponge target outside reachable correction range')
        print(json.dumps(dict(sponge_views=int(sum(keep)),sponge_world_estimate_m=(pos+xy).tolist(),
                           sponge_shift_mm=(1000*target.delta).tolist(),sponge_yaw_deg=float(np.rad2deg(target.turn)),
                           axis_agreement=float(abs(axis)))),flush=True)
        return target


def audit(root):
    """Compare the open-loop geometric correction to independently collected successful grasps."""
    import pyarrow.parquet as pq
    cfg=json.loads((root/'training/seed/sponge-camera.json').read_text())
    donor=np.array(cfg['donor_grasp'])
    stats={}
    for split in ('train','validation'):
        folder=root/'training/snapshots/pick_sponge'/split
        errors=[]
        missed=0
        for p in sorted(folder.glob('data/*/*.parquet')):
            path=next(folder.glob('videos/*/observation.images.head/'+p.stem+'.mp4'))
            cap=cv2.VideoCapture(str(path))
            ok, frame=cap.read()
            cap.release()
            if not ok: raise IOError(path)
            a=np.asarray(pq.read_table(p,columns=['action'])['action'].to_pylist())
            i=np.flatnonzero((a[:-1,-1]>0) & (a[1:,-1]<0))[0]+1
            try:
                tracker=SpongeTarget(cfg, frame[:,:,::-1],verbose=False)
            except ValueError:
                missed+=1
                continue
            target=tracker.action(donor.copy(),i,len(a))
            errors.append([np.linalg.norm(a[i,6:9]-v[7:10])*1000 for v in (donor,target)])
        stats[split]=dict(detected=len(errors),missed=missed,
                          median_raw_corrected_mm=np.median(errors,axis=0).tolist() if errors else None,
                          p90_raw_corrected_mm=np.percentile(errors,90,axis=0).tolist() if errors else None)
    print(json.dumps(stats),flush=True)


if __name__ == '__main__':
    import sys
    root=Path('/workspace/hero')
    if '--audit' in sys.argv:audit(root)
    else:calibrate(root)
