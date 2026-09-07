"""Read-only input aggregation to Phase20-only outputs."""
import json
import statistics as st
import common20 as c

def main():
    queue=json.loads((c.PHASE/"jobs/queue.json").read_text())
    completed={}
    for row in queue:
        p=c.PHASE/"state"/f"{row['job_id']}.done.json"
        if p.exists(): completed[row["job_id"]]=json.loads(p.read_text())
    summary={"status":"COMPLETE" if len(completed)==len(queue) else "PARTIAL",
             "n_completed":len(completed),"n_planned":len(queue),"time":c.now(),"groups":{},
             "paired_stage_minus_event":{}}
    for variant in ("A4SCG","A4ECG"):
        for protocol in ("P1","P2","P3"):
            rows=[r for r in queue if r["variant"]==variant and r["protocol_tag"]==protocol]
            done=[completed[r["job_id"]] for r in rows if r["job_id"] in completed]
            vals=[r["metrics"]["macro_f1"] for r in done]
            if vals: summary["groups"][f"{variant}_{protocol}"]={
                "n":len(vals),"expected":len(rows),"mean":st.mean(vals),
                "std":st.stdev(vals) if len(vals)>1 else None,
                "runs":[r["run_dir"] for r in done],
                "shuffle_mean":{k:st.mean(r["shuffle"][k]["macro_f1"] for r in done)
                                for k in ("reverse","rotate1","swap_pairs")}}
    for protocol in ("P1","P2","P3"):
        paired={}
        for row in queue:
            if row["protocol_tag"]==protocol and row["job_id"] in completed:
                paired.setdefault((row["fold"],row["seed"]),{})[row["variant"]]=completed[row["job_id"]]["metrics"]["macro_f1"]
        vals=[r["A4SCG"]-r["A4ECG"] for r in paired.values() if len(r)==2]
        if vals: summary["paired_stage_minus_event"][protocol]={
            "n":len(vals),"mean":st.mean(vals),"std":st.stdev(vals) if len(vals)>1 else None,
            "wins":sum(x>0 for x in vals),"losses":sum(x<0 for x in vals),
            "ties":sum(x==0 for x in vals)}
    c.write_json(c.PHASE/"analysis/summary.json",summary)
    lines=["# Phase20 结果汇总",f"\n状态：{summary['status']}，{len(completed)}/{len(queue)}。",
           "\n均值和标准差描述运行波动，折×种子不是独立受试者。冒烟不计入正式结果。",
           "\n| 模型/协议 | 已完成/计划 | Macro-F1 mean | std |",
           "|---|---|---|---|"]
    for k,v in summary["groups"].items():
        lines.append(f"| {k} | {v['n']}/{v['expected']} | {v['mean']:.4f} | {v['std']} |")
    lines.append("\n主要配对比较与预先固定的片段置乱结果详见 summary.json。")
    (c.PHASE/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    c.event("aggregate",completed=len(completed),planned=len(queue))

if __name__=="__main__": main()
