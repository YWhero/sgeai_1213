"""Offline physical evidence for the transition. No access from the policy."""
import json
import sys
from pathlib import Path
import numpy as np

def summarize(folder):
    rows=[json.loads(s) for s in (folder/"parts-trace.jsonl").read_text().splitlines() if s]
    pos=np.array([r["part"] for r in rows]); base=np.array([r["base"] for r in rows])
    wrist=np.array([r["right"] for r in rows])
    z0=pos[0,2]; high=np.flatnonzero(pos[:,2]>z0+.20)
    report={"rows":len(rows),"peak_lift_m":float(pos[:,2].max()-z0)}
    if high.size:
        i=int(high[0]); above=np.flatnonzero(pos[i:,2]<z0+.13)
        j=i+int(above[0]) if above.size else len(pos)-1
        distance=np.linalg.norm(pos[i:j+1]-wrist[i:j+1],axis=1)
        report.update(lift_tick=rows[i]["tick"],last_elevated_tick=rows[j]["tick"],
               elevated_part_xy_m=float(np.linalg.norm(pos[i:j+1,:2]-pos[i,:2],axis=1).max()),
               elevated_base_xy_m=float(np.linalg.norm(base[i:j+1,:2]-base[i,:2],axis=1).max()),
               wrist_part_distance_range_mm=float(1000*np.ptp(distance)))
    scores=sorted(folder.glob("episodes/**/score.json"))
    if scores:
        result=json.loads(scores[0].read_text())
        report.update(score=result.get("process_score"),tray_credit=result["points"].get("3_part_in_box_stable"))
    report["last_part_xyz"]=pos[-1].tolist()
    log=folder/"client.log"
    if report.get("tray_credit") or (log.exists() and '"through old disk release"' in log.read_text()):
        ticks=np.array([r["tick"] for r in rows])
        tail=ticks>=ticks[-1]-50
        if tail.sum()>=6:
            xy_center_x,xy_center_y,half_extent,rim_z=json.loads(
                Path("/workspace/hero/training/seed/scene.json").read_text())["tray_geometry"]
            speeds=np.linalg.norm(np.diff(pos[tail],axis=0),axis=1)/(np.diff(ticks[tail])*.02)
            clearance=np.linalg.norm(wrist[tail]-pos[tail],axis=1)
            offset=np.max(np.abs(pos[tail,:2]-[xy_center_x,xy_center_y]))
            report.update(stability_window="last 1 s of this recording",
                          post_release_peak_speed_mps=float(speeds.max()),
                          post_release_min_wrist_separation_m=float(clearance.min()),
                          post_release_stable=bool(offset<half_extent and pos[tail,2].max()<rim_z
                              and speeds.max()<.05 and clearance.min()>.15))
    return report

if __name__=="__main__":
    folder=Path(sys.argv[1])
    record=summarize(folder)
    (folder/"carry-report.json").write_text(json.dumps(record,indent=2))
    print(json.dumps(record))
