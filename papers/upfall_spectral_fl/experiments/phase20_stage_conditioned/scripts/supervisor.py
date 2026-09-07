"""One job at a time on a twice-confirmed idle GPU. Detaches from SSH."""
import fcntl
import json
import os
import subprocess as sp
import sys
import time
import traceback
import common20 as c

SCRIPTS=c.PHASE/"scripts"

def gpu_status():
    text=sp.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"],text=True,timeout=20)
    return [dict(index=int(a),uuid=b.strip(),mem=int(m),util=int(u))
            for a,b,m,u in (line.split(",") for line in text.strip().splitlines())]

def get_gpu(job):
    streak={}
    last_report=0
    while True:
        if (c.PHASE/"state/PAUSE").exists(): raise RuntimeError("PAUSE requested")
        status=gpu_status()
        for g in status:
            idx=g["index"]
            idle=g["mem"]<=100 and g["util"]<=5
            streak[idx]=streak.get(idx,0)+1 if idle else 0
            if streak[idx]>=2:
                # Advisory coordination for our own launches only.
                handle=open(f"/tmp/shaokun_phase20_gpu{idx}.lock","a")
                try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                fresh=next(x for x in gpu_status() if x["index"]==idx)
                if fresh["mem"]<=100 and fresh["util"]<=5:
                    return fresh,handle
                handle.close()
        if time.time()-last_report>300:
            c.event("waiting_for_idle_gpu",job_id=job["job_id"],gpu_status=status)
            last_report=time.time()
        time.sleep(20)

def do_job(row):
    marker=c.PHASE/"state"/f"{row['job_id']}.done.json"
    if marker.exists():
        c.event("skip_verified_completed",job_id=row["job_id"])
        return
    failed=c.PHASE/"state"/f"{row['job_id']}.failed.json"
    if failed.exists(): raise RuntimeError(f"Previous failure needs inspection: {row['job_id']}")
    gpu,lock=get_gpu(row)
    log=c.PHASE/"logs"/f"{row['job_id']}.log"
    if log.exists(): raise RuntimeError(f"Existing job log needs inspection: {log}")
    command=[sys.executable,"-B","-u",str(SCRIPTS/"run_job.py"),"--job-id",row["job_id"]]
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu["uuid"],PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               MPLCONFIGDIR=str(c.PHASE/"state/matplotlib"),PYTHONUNBUFFERED="1")
    with log.open("x") as f:
        proc=sp.Popen(command,cwd=c.ROOT,env=env,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,
                      start_new_session=True)
        started=time.monotonic()
        current={"status":"RUNNING","job_id":row["job_id"],"pid":proc.pid,
                 "supervisor_pid":os.getpid(),"gpu":gpu,"log":str(log),"command":command,
                 "started_at":c.now(),"smoke":row["smoke"]}
        c.write_json(c.PHASE/"state/current.json",current)
        c.event("launch",**current)
        last=0
        while proc.poll() is None:
            if time.monotonic()-started>8*3600:
                proc.terminate()  # only the direct child of this supervisor
                try: proc.wait(30)
                except sp.TimeoutExpired:
                    proc.kill(); proc.wait()
                c.write_json(failed,{"reason":"8h job timeout","time":c.now(),"pid":proc.pid})
                raise RuntimeError("Own job exceeded 8h timeout")
            if time.monotonic()-last>60:
                current.update(checked_at=c.now(),log_bytes=log.stat().st_size)
                c.write_json(c.PHASE/"state/current.json",current)
                last=time.monotonic()
            time.sleep(10)
    lock.close()
    if proc.returncode!=0 or not marker.exists():
        c.write_json(failed,{"returncode":proc.returncode,"time":c.now(),"log":str(log)})
        raise RuntimeError(f"Job failed: {row['job_id']} (no automatic retry)")
    c.event("process_complete",job_id=row["job_id"],seconds=round(time.monotonic()-started))

def main():
    lock=(c.PHASE/"state/supervisor.lock").open("a")
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError("Phase20 supervisor already active")
    c.verify_snapshot()
    pre=json.loads((c.PHASE/"analysis/preflight.json").read_text())
    assert pre["status"]=="PASS"
    (c.PHASE/"state/supervisor.pid").write_text(str(os.getpid())+"\n")
    c.event("supervisor_start",pid=os.getpid(),max_workers=1)
    smoke=json.loads((c.PHASE/"jobs/smoke.json").read_text())
    do_job(smoke)
    # Progression depends on technical validity only, never on test score.
    c.event("smoke_technical_gate_pass",performance_threshold=None)
    rows=json.loads((c.PHASE/"jobs/queue.json").read_text())
    for row in rows:
        do_job(row)
        result=sp.run([sys.executable,"-B",str(SCRIPTS/"aggregate.py")],cwd=c.ROOT)
        if result.returncode: raise RuntimeError("Aggregation failed")
    c.write_json(c.PHASE/"state/current.json",{"status":"COMPLETE","time":c.now(),"completed":len(rows)})
    c.write_json(c.PHASE/"DONE.json",{"status":"DONE","n_formal_runs":len(rows),"smoke_runs":1,"time":c.now()})
    c.event("supervisor_complete",formal_runs=len(rows))

if __name__=="__main__":
    try: main()
    except Exception as e:
        c.write_json(c.PHASE/"state/current.json",{"status":"FAILED","error":repr(e),"time":c.now()})
        c.event("supervisor_failed",error=repr(e))
        traceback.print_exc()
        sys.exit(1)
