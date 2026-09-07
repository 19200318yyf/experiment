"""CPU integrity checks. Never gates the experiment on test accuracy."""
import copy
import json
import common20 as c
import torch
torch.set_num_threads(1)
import model_scg as scg
runner = scg.install()

def main():
    c.event("preflight_start", device="cpu")
    frozen = c.verify_snapshot()
    options = {"num_segments":4, "spectral_fft_length":8,
               "spectral_window":"rectangular", "spectral_keep_dc":True}
    models = {}
    for variant in ("A4PLR", *scg.VARIANTS):
        runner.set_seed(42)
        models[variant] = scg.build_fusion_model(variant,11,spectral_options=options)
    baseline = models["A4PLR"]
    for variant in scg.VARIANTS:
        for key,value in baseline.state_dict().items():
            assert torch.equal(value,models[variant].state_dict()[key]),key
    assert all(torch.equal(v,models["A4ECG"].state_dict()[k])
               for k,v in models["A4SCG"].state_dict().items())
    torch.manual_seed(101)
    imu=torch.randn(3,140,6)
    camera=torch.randn(3,32,1280)
    checks={}
    for variant,model in models.items():
        model.eval()
        with torch.no_grad():
            clean=model(imu,camera)
            repeat=model(imu,camera)
            assert torch.equal(clean,repeat)
            assert clean.shape==(3,11) and torch.isfinite(clean).all()
            if variant in scg.VARIANTS:
                altered=model(imu,camera,permutation=[3,2,1,0])
            else:
                handle=model.gate_core.spectral_proj.register_forward_hook(
                    lambda module,args,result:result.flip(1))
                altered=model(imu,camera)
                handle.remove()
        diff=float((clean-altered).abs().max())
        if variant!="A4SCG": assert diff<2e-6,(variant,diff)
        model.train()
        torch.nn.functional.cross_entropy(model(imu,camera),
                                           torch.tensor([0,5,10])).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.requires_grad)
        if variant in scg.VARIANTS:
            assert sum(float(p.grad.abs().sum()) for p in model.stage_gate.parameters())>0
        model.eval()
        cloned=copy.deepcopy(model)
        with torch.no_grad():
            assert torch.equal(model(imu,camera),cloned(imu,camera))
        checks[variant]={"parameters":sum(p.numel() for p in model.parameters()),
                         "eval_repeat_identical":True,"shuffle_max_logit_delta":diff,
                         "finite_all_gradients":True,"deepcopy_forward_pass":True}
    torch.manual_seed(177)
    base=torch.randn(4,4,128)
    residual=torch.randn(4,4,128)
    for variant in scg.VARIANTS:
        model=models[variant]
        with torch.no_grad():
            normal=scg.combine(model,base,residual)[0].mean(1)
            shuffled=scg.combine(model,base,residual.flip(1))[0].mean(1)
            diff=float((normal-shuffled).abs().max())
        checks[variant]["controlled_shuffle_delta"]=diff
        assert diff>1e-7 if variant=="A4SCG" else diff<2e-6
    sources=list((c.PHASE.parent/"phase15_macsf_o2_locked/runs").glob("*A2_f0_A4PLR_s42/model.pt"))
    assert len(sources)==1
    baseline.load_state_dict(torch.load(sources[0],map_location="cpu",weights_only=True),strict=True)
    rows=json.loads((c.PHASE/"jobs/queue.json").read_text())
    manifests={}
    for row in rows:
        key=row["protocol"]
        if key in manifests: continue
        path=c.DATA/key
        train=runner.load_samples(path,"train")
        test=runner.load_samples(path,row["eval_split"])
        if row["protocol_tag"]=="P1": selected=test
        else: train,selected=runner.split_inner_val(train,2)
        ids=lambda items:{str(x["event_id"]) for x in items}
        tri,vali,tei=ids(train),ids(selected),ids(test)
        assert not tri & vali
        if row["protocol_tag"]!="P1":
            assert not tri & tei and not vali & tei
        if row["protocol_tag"]=="P2":
            tr_users={x["client_id"] for x in train+selected}
            te_users={x["client_id"] for x in test}
            assert len(tr_users)==12 and len(te_users)==3 and not tr_users & te_users
        manifests[key]={"protocol_tag":row["protocol_tag"],
                        "train_events":sorted(tri),"selection_events":sorted(vali),
                        "evaluation_events":sorted(tei),
                        "training_trials":sorted({runner.sample_trial(x) for x in train}),
                        "selection_trials":sorted({runner.sample_trial(x) for x in selected}),
                        "files":{str(p.relative_to(c.ROOT)):c.sha(p)
                                 for p in sorted(path.rglob("*.pkl")) if p.parent.name=="proposed"}}
    c.write_json(c.PHASE/"analysis/data_manifest.json",manifests)
    report={"status":"PASS","time":c.now(),"snapshot_sha256":frozen,
            "models":checks,"legacy_checkpoint":str(sources[0]),
            "legacy_checkpoint_sha256":c.sha(sources[0]),
            "protocol_counts":{k:{s:len(v[s]) for s in
                                ("train_events","selection_events","evaluation_events")}
                               for k,v in manifests.items()},
            "limitations":["synthetic shuffle sensitivity is structural, not accuracy evidence",
                           "P1 selection and evaluation use the same development data"]}
    c.write_json(c.PHASE/"analysis/preflight.json",report)
    c.event("preflight_pass",report="analysis/preflight.json",models=checks)

if __name__=="__main__":
    try: main()
    except Exception as e:
        c.event("preflight_failed",error=repr(e))
        raise
