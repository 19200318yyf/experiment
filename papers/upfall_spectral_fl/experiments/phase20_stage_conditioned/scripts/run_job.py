"""Run one frozen job, keep selected/final checkpoints distinct, audit shuffles."""
import argparse
import json
import itertools
from pathlib import Path
import common20 as c
import torch
torch.set_num_threads(1)
import numpy as np
from torch.utils.data import DataLoader
import model_scg as scg
runner=scg.install()
from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task

def audit(run_dir, cfg):
    device=torch.device("cuda")
    model=scg.build_fusion_model(cfg.variant,11,spectral_options={
        "num_segments":4,"spectral_fft_length":8,
        "spectral_window":"rectangular","spectral_keep_dc":True}).to(device)
    model.load_state_dict(torch.load(run_dir/"model.pt",map_location=device,weights_only=True),strict=True)
    model.eval()
    samples=runner.load_samples(Path(cfg.protocol_dir),cfg.eval_split)
    task=resolve_task("multiclass")
    label_meta={k:v for k,v in task.items() if k!="num_classes"}
    loader=DataLoader(runner.Phase10Dataset(samples,task["label_key"]),
                      batch_size=4,shuffle=False,collate_fn=runner.phase10_collate)
    perms={"clean":None,"reverse":[3,2,1,0],"rotate1":[1,2,3,0],
           "swap_pairs":[1,0,3,2]}
    records={key:[] for key in perms}
    max_delta={key:0.0 for key in perms}
    with torch.inference_mode():
        for imu,camera,labels,clients,event_ids in loader:
            imu,camera=imu.to(device),camera.to(device)
            normal=model(imu,camera)
            for key,perm in perms.items():
                logits=normal if perm is None else model(imu,camera,permutation=perm)
                assert torch.isfinite(logits).all()
                max_delta[key]=max(max_delta[key],float((logits-normal).abs().max()))
                probs=torch.softmax(logits,1).cpu().tolist()
                for eid,client,true,prob in zip(event_ids,clients.tolist(),labels.tolist(),probs):
                    records[key].append({"event_id":eid,"client_id":int(client),
                                         "true_label":int(true),
                                         "pred_label":int(np.argmax(prob)),"probabilities":prob})
    result={}
    for key,items in records.items():
        metrics=compute_metrics([r["true_label"] for r in items],
                                [r["pred_label"] for r in items],
                                np.asarray([r["probabilities"] for r in items]),
                                num_classes=11,label_meta=label_meta)
        result[key]={"metrics":metrics,"max_logit_delta":max_delta[key]}
        c.write_json(run_dir/f"audit_{key}_predictions.json",items)
    original=json.loads((run_dir/"result.json").read_text())[f"{cfg.eval_split}_metrics"]
    for key in ("accuracy","macro_f1"):
        assert abs(original[key]-result["clean"]["metrics"][key])<1e-4,(key,original,result)
    result["note"]="Prespecified permutations after q computation. Diagnostic only; not checkpoint selection."
    c.write_json(run_dir/"shuffle_audit.json",result)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--job-id",required=True)
    args=ap.parse_args()
    rows=json.loads((c.PHASE/"jobs/queue.json").read_text())
    rows+=[json.loads((c.PHASE/"jobs/smoke.json").read_text())]
    row=next(r for r in rows if r["job_id"]==args.job_id)
    code_sha=c.verify_snapshot()
    assert torch.cuda.is_available(),"GPU required; no silent CPU training"
    data=json.loads((c.PHASE/"analysis/data_manifest.json").read_text())[row["protocol"]]
    for rel,h in data["files"].items():
        assert c.sha(c.ROOT/rel)==h, f"Data changed: {rel}"
    cfg=c.config(row,runner)
    out=c.PHASE/("smoke" if row["smoke"] else "runs")/row["job_id"]
    marker=c.PHASE/"state"/f"{row['job_id']}.done.json"
    if marker.exists(): raise RuntimeError("Job already finished; refusing duplicate")
    c.event("job_start",job_id=row["job_id"],variant=row["variant"],rounds=row["rounds"],
            source_manifest=code_sha,gpu=torch.cuda.get_device_name(0))
    result=runner.run_unified_experiment(cfg,out,quiet=False)
    run_dir=Path(result["run_dir"])
    summary=json.loads((run_dir/"result.json").read_text())
    assert len(summary["round_history"])==row["rounds"]
    assert (run_dir/f"round{row['rounds']}_checkpoint.pt").is_file()
    expected=len(data["evaluation_events"])
    preds=json.loads((run_dir/f"{cfg.eval_split}_predictions.json").read_text())
    assert len(preds)==expected
    assert {str(r["event_id"]) for r in preds}==set(data["evaluation_events"])
    metrics=summary[f"{cfg.eval_split}_metrics"]
    assert all(np.isfinite(metrics[k]) for k in ("macro_f1","accuracy"))
    shuffle=audit(run_dir,cfg)
    meta={"status":"DONE","job_id":row["job_id"],"config":row,"time":c.now(),
          "best_round":summary["best_round"],"run_dir":str(run_dir),
          "source_manifest_sha256":code_sha,"checkpoint_sha256":c.sha(run_dir/"model.pt"),
          "smoke_not_paper_result":row["smoke"],
          "metrics":{k:metrics[k] for k in ("macro_f1","accuracy")},
          "shuffle":{k:{"macro_f1":v["metrics"]["macro_f1"],"max_logit_delta":v["max_logit_delta"]}
                     for k,v in shuffle.items() if isinstance(v,dict)}}
    c.write_json(run_dir/"DONE.json",meta)
    c.write_json(marker,meta)
    c.event("job_done",job_id=row["job_id"],run_dir=str(run_dir),best_round=summary["best_round"])

if __name__=="__main__":
    try: main()
    except Exception as e:
        c.event("job_failed",error=repr(e))
        raise
