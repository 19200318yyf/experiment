# Phase20 run log

| Time | Action | Status | Evidence |
|---|---|---|---|
| 2026-09-06 | Created isolated Phase20 directory and plan | PLANNED | PLAN.md |

- 2026-09-06T11:05:02.431627+00:00 Setup finalized. Shared model restored after isolating the unlaunched A4SCG draft. Snapshot and 70 formal jobs plus 1 smoke saved.
- Pre-training diagnostics: keyword spectral_fft_length was invalid for descriptor (use fft_length); class-level a1_gate lookup invalid (use instance); training-mode shuffle was confounded by Dropout and is excluded from evidence. No training launched in these attempts.

- 2026-09-06T11:05:03.322428+00:00 [preflight_start] {"device": "cpu"}

- 2026-09-06T11:05:04.047490+00:00 [preflight_pass] {"report": "analysis/preflight.json", "models": {"A4PLR": {"parameters": 499371, "eval_repeat_identical": true, "shuffle_max_logit_delta": 1.1920928955078125e-07, "finite_all_gradients": true, "deepcopy_forward_pass": true}, "A4SCG": {"parameters": 507628, "eval_repeat_identical": true, "shuffle_max_logit_delta": 9.417533874511719e-06, "finite_all_gradients": true, "deepcopy_forward_pass": true, "controlled_shuffle_delta": 0.012641698122024536}, "A4ECG": {"parameters": 507628, "eval_repeat_identical": true, "shuffle_max_logit_delta": 1.1920928955078125e-07, "finite_all_gradients": true, "deepcopy_forward_pass": true, "controlled_shuffle_delta": 1.1920928955078125e-07}}}

- 2026-09-06T11:06:11.292912+00:00 [supervisor_start] {"pid": 2359507, "max_workers": 1}

- 2026-09-06T11:06:11.364730+00:00 [waiting_for_idle_gpu] {"job_id": "P20_SMOKE_P2_f0_A4SCG_s42_r3", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 50}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 32288, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6078, "util": 99}]}

- 2026-09-06T11:06:31.528230+00:00 [launch] {"status": "RUNNING", "job_id": "P20_SMOKE_P2_f0_A4SCG_s42_r3", "pid": 2359601, "supervisor_pid": 2359507, "gpu": {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_SMOKE_P2_f0_A4SCG_s42_r3.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_SMOKE_P2_f0_A4SCG_s42_r3"], "started_at": "2026-09-06T11:06:31.527790+00:00", "smoke": true}

- 2026-09-06T11:06:32.593643+00:00 [job_start] {"job_id": "P20_SMOKE_P2_f0_A4SCG_s42_r3", "variant": "A4SCG", "rounds": 3, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T11:06:41.498029+00:00 [job_done] {"job_id": "P20_SMOKE_P2_f0_A4SCG_s42_r3", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/smoke/P20_SMOKE_P2_f0_A4SCG_s42_r3/20260906_190641_fedavg_A4SCG_multiclass_s42_P20_SMOKE_P2_f0_A4SCG_s42_r3", "best_round": 3}

- 2026-09-06T11:06:51.529420+00:00 [process_complete] {"job_id": "P20_SMOKE_P2_f0_A4SCG_s42_r3", "seconds": 20}

- 2026-09-06T11:06:51.529876+00:00 [smoke_technical_gate_pass] {"performance_threshold": null}

- 2026-09-06T11:06:51.613767+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4SCG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 38}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 32288, "util": 99}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6078, "util": 99}]}

- 2026-09-06T11:07:11.782230+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4SCG_s42", "pid": 2359831, "supervisor_pid": 2359507, "gpu": {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4SCG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4SCG_s42"], "started_at": "2026-09-06T11:07:11.781694+00:00", "smoke": false}

- 2026-09-06T11:07:12.885886+00:00 [job_start] {"job_id": "P20_P2_f0_A4SCG_s42", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T11:09:19.387191+00:00 Launch verified: smoke passed; first formal P2 fold0 seed42 reached round36/200; supervisor 2359507 is detached (PPID1, own session); GPU3 selected after idle checks. Snapshot hashes and shared-wrapper restoration verified.

- 2026-09-06T11:14:58.738939+00:00 [job_done] {"job_id": "P20_P2_f0_A4SCG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4SCG_s42/20260906_191458_fedavg_A4SCG_multiclass_s42_P20_P2_f0_A4SCG_s42", "best_round": 94}

- 2026-09-06T11:15:01.794792+00:00 [process_complete] {"job_id": "P20_P2_f0_A4SCG_s42", "seconds": 470}

- 2026-09-06T11:15:01.821345+00:00 [aggregate] {"completed": 1, "planned": 70}

- 2026-09-06T11:15:01.911414+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4ECG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 35}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 32288, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T11:15:22.077038+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4ECG_s42", "pid": 2364212, "supervisor_pid": 2359507, "gpu": {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4ECG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4ECG_s42"], "started_at": "2026-09-06T11:15:22.076553+00:00", "smoke": false}

- 2026-09-06T11:15:23.187072+00:00 [job_start] {"job_id": "P20_P2_f0_A4ECG_s42", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T11:23:14.867671+00:00 [job_done] {"job_id": "P20_P2_f0_A4ECG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4ECG_s42/20260906_192314_fedavg_A4ECG_multiclass_s42_P20_P2_f0_A4ECG_s42", "best_round": 119}

- 2026-09-06T11:23:22.089692+00:00 [process_complete] {"job_id": "P20_P2_f0_A4ECG_s42", "seconds": 480}

- 2026-09-06T11:23:22.125509+00:00 [aggregate] {"completed": 2, "planned": 70}

- 2026-09-06T11:23:22.211442+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4SCG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5720, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3486, "util": 99}]}

- 2026-09-06T11:23:42.375227+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4SCG_s43", "pid": 2367997, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4SCG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4SCG_s43"], "started_at": "2026-09-06T11:23:42.374681+00:00", "smoke": false}

- 2026-09-06T11:23:43.500616+00:00 [job_start] {"job_id": "P20_P2_f0_A4SCG_s43", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T11:31:48.832628+00:00 [job_done] {"job_id": "P20_P2_f0_A4SCG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4SCG_s43/20260906_193148_fedavg_A4SCG_multiclass_s43_P20_P2_f0_A4SCG_s43", "best_round": 112}

- 2026-09-06T11:31:52.388936+00:00 [process_complete] {"job_id": "P20_P2_f0_A4SCG_s43", "seconds": 490}

- 2026-09-06T11:31:52.425629+00:00 [aggregate] {"completed": 3, "planned": 70}

- 2026-09-06T11:31:52.514230+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4ECG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 26654, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5720, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T11:32:12.669979+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4ECG_s43", "pid": 2373666, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4ECG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4ECG_s43"], "started_at": "2026-09-06T11:32:12.669411+00:00", "smoke": false}

- 2026-09-06T11:32:13.781383+00:00 [job_start] {"job_id": "P20_P2_f0_A4ECG_s43", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T11:40:03.221993+00:00 [job_done] {"job_id": "P20_P2_f0_A4ECG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4ECG_s43/20260906_194003_fedavg_A4ECG_multiclass_s43_P20_P2_f0_A4ECG_s43", "best_round": 111}

- 2026-09-06T11:40:12.683111+00:00 [process_complete] {"job_id": "P20_P2_f0_A4ECG_s43", "seconds": 480}

- 2026-09-06T11:40:12.720317+00:00 [aggregate] {"completed": 4, "planned": 70}

- 2026-09-06T11:40:12.803972+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4SCG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5720, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T11:40:32.950669+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4SCG_s44", "pid": 2378075, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4SCG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4SCG_s44"], "started_at": "2026-09-06T11:40:32.950170+00:00", "smoke": false}

- 2026-09-06T11:40:34.063227+00:00 [job_start] {"job_id": "P20_P2_f0_A4SCG_s44", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T11:48:29.366708+00:00 [job_done] {"job_id": "P20_P2_f0_A4SCG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4SCG_s44/20260906_194829_fedavg_A4SCG_multiclass_s44_P20_P2_f0_A4SCG_s44", "best_round": 94}

- 2026-09-06T11:48:32.963138+00:00 [process_complete] {"job_id": "P20_P2_f0_A4SCG_s44", "seconds": 480}

- 2026-09-06T11:48:32.994876+00:00 [aggregate] {"completed": 5, "planned": 70}

- 2026-09-06T11:48:33.078506+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4ECG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 68}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5720, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3486, "util": 99}]}

- 2026-09-06T11:48:53.245918+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4ECG_s44", "pid": 2381933, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4ECG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4ECG_s44"], "started_at": "2026-09-06T11:48:53.245415+00:00", "smoke": false}

- 2026-09-06T11:48:54.346616+00:00 [job_start] {"job_id": "P20_P2_f0_A4ECG_s44", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T11:56:57.839498+00:00 [job_done] {"job_id": "P20_P2_f0_A4ECG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4ECG_s44/20260906_195657_fedavg_A4ECG_multiclass_s44_P20_P2_f0_A4ECG_s44", "best_round": 73}

- 2026-09-06T11:57:03.259826+00:00 [process_complete] {"job_id": "P20_P2_f0_A4ECG_s44", "seconds": 490}

- 2026-09-06T11:57:03.296030+00:00 [aggregate] {"completed": 6, "planned": 70}

- 2026-09-06T11:57:03.383000+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4SCG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 11}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5670, "util": 100}]}

- 2026-09-06T11:57:23.553252+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4SCG_s45", "pid": 2387603, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4SCG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4SCG_s45"], "started_at": "2026-09-06T11:57:23.552694+00:00", "smoke": false}

- 2026-09-06T11:57:24.643314+00:00 [job_start] {"job_id": "P20_P2_f0_A4SCG_s45", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T12:05:16.723593+00:00 [job_done] {"job_id": "P20_P2_f0_A4SCG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4SCG_s45/20260906_200516_fedavg_A4SCG_multiclass_s45_P20_P2_f0_A4SCG_s45", "best_round": 88}

- 2026-09-06T12:05:23.567455+00:00 [process_complete] {"job_id": "P20_P2_f0_A4SCG_s45", "seconds": 480}

- 2026-09-06T12:05:23.606529+00:00 [aggregate] {"completed": 7, "planned": 70}

- 2026-09-06T12:05:23.692453+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4ECG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 100}]}

- 2026-09-06T12:05:43.857116+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4ECG_s45", "pid": 2392156, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4ECG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4ECG_s45"], "started_at": "2026-09-06T12:05:43.856527+00:00", "smoke": false}

- 2026-09-06T12:05:44.959717+00:00 [job_start] {"job_id": "P20_P2_f0_A4ECG_s45", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T12:13:44.026563+00:00 [job_done] {"job_id": "P20_P2_f0_A4ECG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4ECG_s45/20260906_201343_fedavg_A4ECG_multiclass_s45_P20_P2_f0_A4ECG_s45", "best_round": 77}

- 2026-09-06T12:13:53.871022+00:00 [process_complete] {"job_id": "P20_P2_f0_A4ECG_s45", "seconds": 490}

- 2026-09-06T12:13:53.908003+00:00 [aggregate] {"completed": 8, "planned": 70}

- 2026-09-06T12:13:53.997478+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4SCG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 97}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 100}]}

- 2026-09-06T12:14:14.161324+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4SCG_s46", "pid": 2395855, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4SCG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4SCG_s46"], "started_at": "2026-09-06T12:14:14.160803+00:00", "smoke": false}

- 2026-09-06T12:14:15.251414+00:00 [job_start] {"job_id": "P20_P2_f0_A4SCG_s46", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T12:21:55.451216+00:00 [job_done] {"job_id": "P20_P2_f0_A4SCG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4SCG_s46/20260906_202155_fedavg_A4SCG_multiclass_s46_P20_P2_f0_A4SCG_s46", "best_round": 86}

- 2026-09-06T12:22:04.174637+00:00 [process_complete] {"job_id": "P20_P2_f0_A4SCG_s46", "seconds": 470}

- 2026-09-06T12:22:04.211720+00:00 [aggregate] {"completed": 9, "planned": 70}

- 2026-09-06T12:22:05.478250+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f0_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 24974, "util": 5}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 100}]}

- 2026-09-06T12:22:25.644812+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f0_A4ECG_s46", "pid": 2400225, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f0_A4ECG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f0_A4ECG_s46"], "started_at": "2026-09-06T12:22:25.644209+00:00", "smoke": false}

- 2026-09-06T12:22:26.795481+00:00 [job_start] {"job_id": "P20_P2_f0_A4ECG_s46", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T12:29:46.549918+00:00 [job_done] {"job_id": "P20_P2_f0_A4ECG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f0_A4ECG_s46/20260906_202946_fedavg_A4ECG_multiclass_s46_P20_P2_f0_A4ECG_s46", "best_round": 85}

- 2026-09-06T12:29:55.657609+00:00 [process_complete] {"job_id": "P20_P2_f0_A4ECG_s46", "seconds": 450}

- 2026-09-06T12:29:55.693651+00:00 [aggregate] {"completed": 10, "planned": 70}

- 2026-09-06T12:29:55.780924+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4SCG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 100}]}

- 2026-09-06T12:30:15.954734+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4SCG_s42", "pid": 2404488, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4SCG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4SCG_s42"], "started_at": "2026-09-06T12:30:15.954189+00:00", "smoke": false}

- 2026-09-06T12:30:17.067898+00:00 [job_start] {"job_id": "P20_P2_f1_A4SCG_s42", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T12:37:46.510829+00:00 [job_done] {"job_id": "P20_P2_f1_A4SCG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4SCG_s42/20260906_203746_fedavg_A4SCG_multiclass_s42_P20_P2_f1_A4SCG_s42", "best_round": 101}

- 2026-09-06T12:37:55.967634+00:00 [process_complete] {"job_id": "P20_P2_f1_A4SCG_s42", "seconds": 460}

- 2026-09-06T12:37:55.993506+00:00 [aggregate] {"completed": 11, "planned": 70}

- 2026-09-06T12:37:56.079920+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 32}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 99}]}

- 2026-09-06T12:38:16.240010+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4ECG_s42", "pid": 2407757, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4ECG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4ECG_s42"], "started_at": "2026-09-06T12:38:16.239496+00:00", "smoke": false}

- 2026-09-06T12:38:17.326715+00:00 [job_start] {"job_id": "P20_P2_f1_A4ECG_s42", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T12:46:08.812883+00:00 [job_done] {"job_id": "P20_P2_f1_A4ECG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4ECG_s42/20260906_204608_fedavg_A4ECG_multiclass_s42_P20_P2_f1_A4ECG_s42", "best_round": 101}

- 2026-09-06T12:46:16.253093+00:00 [process_complete] {"job_id": "P20_P2_f1_A4ECG_s42", "seconds": 480}

- 2026-09-06T12:46:16.291167+00:00 [aggregate] {"completed": 12, "planned": 70}

- 2026-09-06T12:46:16.380724+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4SCG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 15844, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5816, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 100}]}

- 2026-09-06T12:46:36.548353+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4SCG_s43", "pid": 2412760, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4SCG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4SCG_s43"], "started_at": "2026-09-06T12:46:36.547774+00:00", "smoke": false}

- 2026-09-06T12:46:37.654734+00:00 [job_start] {"job_id": "P20_P2_f1_A4SCG_s43", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T12:54:11.387051+00:00 [job_done] {"job_id": "P20_P2_f1_A4SCG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4SCG_s43/20260906_205411_fedavg_A4SCG_multiclass_s43_P20_P2_f1_A4SCG_s43", "best_round": 115}

- 2026-09-06T12:54:16.560214+00:00 [process_complete] {"job_id": "P20_P2_f1_A4SCG_s43", "seconds": 460}

- 2026-09-06T12:54:16.598079+00:00 [aggregate] {"completed": 13, "planned": 70}

- 2026-09-06T12:54:16.689437+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 19074, "util": 92}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 22910, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5816, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5210, "util": 100}]}

- 2026-09-06T12:54:36.866204+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4ECG_s43", "pid": 2416389, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4ECG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4ECG_s43"], "started_at": "2026-09-06T12:54:36.865704+00:00", "smoke": false}

- 2026-09-06T12:54:38.022324+00:00 [job_start] {"job_id": "P20_P2_f1_A4ECG_s43", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T13:02:21.559800+00:00 [job_done] {"job_id": "P20_P2_f1_A4ECG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4ECG_s43/20260906_210221_fedavg_A4ECG_multiclass_s43_P20_P2_f1_A4ECG_s43", "best_round": 122}

- 2026-09-06T13:02:26.878639+00:00 [process_complete] {"job_id": "P20_P2_f1_A4ECG_s43", "seconds": 470}

- 2026-09-06T13:02:26.906151+00:00 [aggregate] {"completed": 14, "planned": 70}

- 2026-09-06T13:02:26.993317+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4SCG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 54}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 32250, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 22910, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5816, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 99}]}

- 2026-09-06T13:02:47.478605+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4SCG_s44", "pid": 2421794, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 17, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4SCG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4SCG_s44"], "started_at": "2026-09-06T13:02:47.478086+00:00", "smoke": false}

- 2026-09-06T13:02:48.603261+00:00 [job_start] {"job_id": "P20_P2_f1_A4SCG_s44", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T13:12:18.818232+00:00 [job_done] {"job_id": "P20_P2_f1_A4SCG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4SCG_s44/20260906_211218_fedavg_A4SCG_multiclass_s44_P20_P2_f1_A4SCG_s44", "best_round": 105}

- 2026-09-06T13:12:27.493574+00:00 [process_complete] {"job_id": "P20_P2_f1_A4SCG_s44", "seconds": 580}

- 2026-09-06T13:12:27.519122+00:00 [aggregate] {"completed": 15, "planned": 70}

- 2026-09-06T13:12:27.600244+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 36}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18639, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5816, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 100}]}

- 2026-09-06T13:12:47.768498+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4ECG_s44", "pid": 2429361, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4ECG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4ECG_s44"], "started_at": "2026-09-06T13:12:47.767979+00:00", "smoke": false}

- 2026-09-06T13:12:48.888131+00:00 [job_start] {"job_id": "P20_P2_f1_A4ECG_s44", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T13:20:37.493733+00:00 [job_done] {"job_id": "P20_P2_f1_A4ECG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4ECG_s44/20260906_212037_fedavg_A4ECG_multiclass_s44_P20_P2_f1_A4ECG_s44", "best_round": 59}

- 2026-09-06T13:20:47.780964+00:00 [process_complete] {"job_id": "P20_P2_f1_A4ECG_s44", "seconds": 480}

- 2026-09-06T13:20:47.817666+00:00 [aggregate] {"completed": 16, "planned": 70}

- 2026-09-06T13:20:47.909862+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4SCG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 97}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18639, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 98}]}

- 2026-09-06T13:21:08.084585+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4SCG_s45", "pid": 2434023, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4SCG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4SCG_s45"], "started_at": "2026-09-06T13:21:08.084026+00:00", "smoke": false}

- 2026-09-06T13:21:09.184356+00:00 [job_start] {"job_id": "P20_P2_f1_A4SCG_s45", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T13:28:44.549320+00:00 [job_done] {"job_id": "P20_P2_f1_A4SCG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4SCG_s45/20260906_212844_fedavg_A4SCG_multiclass_s45_P20_P2_f1_A4SCG_s45", "best_round": 120}

- 2026-09-06T13:28:48.096770+00:00 [process_complete] {"job_id": "P20_P2_f1_A4SCG_s45", "seconds": 460}

- 2026-09-06T13:28:48.126496+00:00 [aggregate] {"completed": 17, "planned": 70}

- 2026-09-06T13:28:48.216295+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 87}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16558, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T13:29:08.379866+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4ECG_s45", "pid": 2439162, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4ECG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4ECG_s45"], "started_at": "2026-09-06T13:29:08.379246+00:00", "smoke": false}

- 2026-09-06T13:29:09.510378+00:00 [job_start] {"job_id": "P20_P2_f1_A4ECG_s45", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T13:36:57.660039+00:00 [job_done] {"job_id": "P20_P2_f1_A4ECG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4ECG_s45/20260906_213657_fedavg_A4ECG_multiclass_s45_P20_P2_f1_A4ECG_s45", "best_round": 111}

- 2026-09-06T13:36:58.392764+00:00 [process_complete] {"job_id": "P20_P2_f1_A4ECG_s45", "seconds": 470}

- 2026-09-06T13:36:58.429604+00:00 [aggregate] {"completed": 18, "planned": 70}

- 2026-09-06T13:36:58.520013+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4SCG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 97}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14471, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 100}]}

- 2026-09-06T13:37:18.694231+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4SCG_s46", "pid": 2443863, "supervisor_pid": 2359507, "gpu": {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4SCG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4SCG_s46"], "started_at": "2026-09-06T13:37:18.693704+00:00", "smoke": false}

- 2026-09-06T13:37:19.788285+00:00 [job_start] {"job_id": "P20_P2_f1_A4SCG_s46", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T13:44:58.499943+00:00 [job_done] {"job_id": "P20_P2_f1_A4SCG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4SCG_s46/20260906_214458_fedavg_A4SCG_multiclass_s46_P20_P2_f1_A4SCG_s46", "best_round": 128}

- 2026-09-06T13:45:08.706758+00:00 [process_complete] {"job_id": "P20_P2_f1_A4SCG_s46", "seconds": 470}

- 2026-09-06T13:45:08.746179+00:00 [aggregate] {"completed": 19, "planned": 70}

- 2026-09-06T13:45:08.831763+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 14, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 5956, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 100}]}

- 2026-09-06T13:50:11.415772+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 10}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5752, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 98}]}

- 2026-09-06T13:55:12.833474+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5752, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 100}]}

- 2026-09-06T14:00:14.173643+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 97}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 87}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5752, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 99}]}

- 2026-09-06T14:05:15.606629+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5752, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 99}]}

- 2026-09-06T14:10:16.905613+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 22582, "util": 85}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3496, "util": 100}]}

- 2026-09-06T14:15:19.452843+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 99}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 100}]}

- 2026-09-06T14:20:20.791208+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 97}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3748, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 100}]}

- 2026-09-06T14:25:23.877368+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 19214, "util": 96}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 100}]}

- 2026-09-06T14:30:26.541511+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 63}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 25428, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 100}]}

- 2026-09-06T14:35:27.832343+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 97}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19110, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3288, "util": 98}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 100}]}

- 2026-09-06T14:40:29.136400+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 85}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 17023, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5240, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5722, "util": 99}]}

- 2026-09-06T14:45:31.352936+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 26214, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 26384, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 17023, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5752, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 100}]}

- 2026-09-06T14:50:32.794264+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12726, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5752, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T14:55:34.077608+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 18444, "util": 85}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 99}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12726, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5752, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T15:00:36.176416+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 97}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12726, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6182, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3252, "util": 98}]}

- 2026-09-06T15:05:37.458959+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 99}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 22472, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5572, "util": 100}]}

- 2026-09-06T15:10:38.778570+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28334, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 97}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 22472, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T15:15:40.084410+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 99}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 22472, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T15:20:42.710011+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 97}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 22472, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3488, "util": 99}]}

- 2026-09-06T15:25:45.277563+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18201, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3488, "util": 99}]}

- 2026-09-06T15:30:46.601411+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28336, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18201, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6082, "util": 100}]}

- 2026-09-06T15:35:47.895943+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 28054, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18201, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6082, "util": 99}]}

- 2026-09-06T15:40:50.491484+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 4}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 11850, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 100}]}

- 2026-09-06T15:45:52.900311+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14408, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3282, "util": 99}]}

- 2026-09-06T15:50:55.202427+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 10234, "util": 99}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5384, "util": 99}]}

- 2026-09-06T15:55:56.700946+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 2}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 85}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 5934, "util": 98}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T16:00:59.347155+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 2}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 19424, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 5954, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3462, "util": 99}]}

- 2026-09-06T16:06:00.590956+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 26384, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18672, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3506, "util": 100}]}

- 2026-09-06T16:11:02.001075+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16585, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 3506, "util": 99}]}

- 2026-09-06T16:16:03.273634+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 18982, "util": 84}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16585, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6078, "util": 100}]}

- 2026-09-06T16:21:05.125201+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 21684, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12288, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6078, "util": 100}]}

- 2026-09-06T16:25:47.013317+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f1_A4ECG_s46", "pid": 2543072, "supervisor_pid": 2359507, "gpu": {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f1_A4ECG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f1_A4ECG_s46"], "started_at": "2026-09-06T16:25:47.012767+00:00", "smoke": false}

- 2026-09-06T16:25:48.147192+00:00 [job_start] {"job_id": "P20_P2_f1_A4ECG_s46", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T16:33:31.975318+00:00 [job_done] {"job_id": "P20_P2_f1_A4ECG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f1_A4ECG_s46/20260907_003331_fedavg_A4ECG_multiclass_s46_P20_P2_f1_A4ECG_s46", "best_round": 107}

- 2026-09-06T16:33:37.026343+00:00 [process_complete] {"job_id": "P20_P2_f1_A4ECG_s46", "seconds": 470}

- 2026-09-06T16:33:37.064506+00:00 [aggregate] {"completed": 20, "planned": 70}

- 2026-09-06T16:33:37.155370+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4SCG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2196, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16024, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T16:33:57.314258+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4SCG_s42", "pid": 2547727, "supervisor_pid": 2359507, "gpu": {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4SCG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4SCG_s42"], "started_at": "2026-09-06T16:33:57.313698+00:00", "smoke": false}

- 2026-09-06T16:33:59.447863+00:00 [job_start] {"job_id": "P20_P2_f2_A4SCG_s42", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T16:41:35.133773+00:00 [job_done] {"job_id": "P20_P2_f2_A4SCG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4SCG_s42/20260907_004134_fedavg_A4SCG_multiclass_s42_P20_P2_f2_A4SCG_s42", "best_round": 95}

- 2026-09-06T16:41:37.326569+00:00 [process_complete] {"job_id": "P20_P2_f2_A4SCG_s42", "seconds": 460}

- 2026-09-06T16:41:37.356081+00:00 [aggregate] {"completed": 21, "planned": 70}

- 2026-09-06T16:41:37.450698+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4ECG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 85}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 2198, "util": 100}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 11848, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T16:41:57.602193+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4ECG_s42", "pid": 2551659, "supervisor_pid": 2359507, "gpu": {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4ECG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4ECG_s42"], "started_at": "2026-09-06T16:41:57.601580+00:00", "smoke": false}

- 2026-09-06T16:41:58.744229+00:00 [job_start] {"job_id": "P20_P2_f2_A4ECG_s42", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T16:49:48.767982+00:00 [job_done] {"job_id": "P20_P2_f2_A4ECG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4ECG_s42/20260907_004948_fedavg_A4ECG_multiclass_s42_P20_P2_f2_A4ECG_s42", "best_round": 142}

- 2026-09-06T16:49:57.615238+00:00 [process_complete] {"job_id": "P20_P2_f2_A4ECG_s42", "seconds": 480}

- 2026-09-06T16:49:57.652805+00:00 [aggregate] {"completed": 22, "planned": 70}

- 2026-09-06T16:49:57.742635+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4SCG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 6}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 11848, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T16:50:17.896844+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4SCG_s43", "pid": 2556263, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4SCG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4SCG_s43"], "started_at": "2026-09-06T16:50:17.896305+00:00", "smoke": false}

- 2026-09-06T16:50:19.014991+00:00 [job_start] {"job_id": "P20_P2_f2_A4SCG_s43", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T16:58:10.323670+00:00 [job_done] {"job_id": "P20_P2_f2_A4SCG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4SCG_s43/20260907_005810_fedavg_A4SCG_multiclass_s43_P20_P2_f2_A4SCG_s43", "best_round": 131}

- 2026-09-06T16:58:17.908576+00:00 [process_complete] {"job_id": "P20_P2_f2_A4SCG_s43", "seconds": 480}

- 2026-09-06T16:58:17.941981+00:00 [aggregate] {"completed": 23, "planned": 70}

- 2026-09-06T16:58:18.026158+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4ECG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19080, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 98}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T16:58:38.184271+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4ECG_s43", "pid": 2560973, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4ECG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4ECG_s43"], "started_at": "2026-09-06T16:58:38.183726+00:00", "smoke": false}

- 2026-09-06T16:58:39.290999+00:00 [job_start] {"job_id": "P20_P2_f2_A4ECG_s43", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T17:06:25.050299+00:00 [job_done] {"job_id": "P20_P2_f2_A4ECG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4ECG_s43/20260907_010624_fedavg_A4ECG_multiclass_s43_P20_P2_f2_A4ECG_s43", "best_round": 143}

- 2026-09-06T17:06:28.196900+00:00 [process_complete] {"job_id": "P20_P2_f2_A4ECG_s43", "seconds": 470}

- 2026-09-06T17:06:28.234328+00:00 [aggregate] {"completed": 24, "planned": 70}

- 2026-09-06T17:06:28.319659+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4SCG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16993, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T17:06:48.469870+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4SCG_s44", "pid": 2564999, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4SCG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4SCG_s44"], "started_at": "2026-09-06T17:06:48.469595+00:00", "smoke": false}

- 2026-09-06T17:06:49.612567+00:00 [job_start] {"job_id": "P20_P2_f2_A4SCG_s44", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T17:14:37.815743+00:00 [job_done] {"job_id": "P20_P2_f2_A4SCG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4SCG_s44/20260907_011437_fedavg_A4SCG_multiclass_s44_P20_P2_f2_A4SCG_s44", "best_round": 80}

- 2026-09-06T17:14:48.481405+00:00 [process_complete] {"job_id": "P20_P2_f2_A4SCG_s44", "seconds": 480}

- 2026-09-06T17:14:48.520883+00:00 [aggregate] {"completed": 25, "planned": 70}

- 2026-09-06T17:14:48.603012+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4ECG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 42}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12726, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3498, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T17:15:08.768124+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4ECG_s44", "pid": 2569517, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4ECG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4ECG_s44"], "started_at": "2026-09-06T17:15:08.767498+00:00", "smoke": false}

- 2026-09-06T17:15:09.919896+00:00 [job_start] {"job_id": "P20_P2_f2_A4ECG_s44", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T17:23:02.878469+00:00 [job_done] {"job_id": "P20_P2_f2_A4ECG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4ECG_s44/20260907_012302_fedavg_A4ECG_multiclass_s44_P20_P2_f2_A4ECG_s44", "best_round": 74}

- 2026-09-06T17:23:08.781163+00:00 [process_complete] {"job_id": "P20_P2_f2_A4ECG_s44", "seconds": 480}

- 2026-09-06T17:23:08.817026+00:00 [aggregate] {"completed": 26, "planned": 70}

- 2026-09-06T17:23:08.900387+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4SCG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 2}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12726, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T17:23:29.053135+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4SCG_s45", "pid": 2574104, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4SCG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4SCG_s45"], "started_at": "2026-09-06T17:23:29.052485+00:00", "smoke": false}

- 2026-09-06T17:23:30.170929+00:00 [job_start] {"job_id": "P20_P2_f2_A4SCG_s45", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T17:32:04.482170+00:00 [job_done] {"job_id": "P20_P2_f2_A4SCG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4SCG_s45/20260907_013204_fedavg_A4SCG_multiclass_s45_P20_P2_f2_A4SCG_s45", "best_round": 58}

- 2026-09-06T17:32:07.913928+00:00 [process_complete] {"job_id": "P20_P2_f2_A4SCG_s45", "seconds": 519}

- 2026-09-06T17:32:07.951933+00:00 [aggregate] {"completed": 27, "planned": 70}

- 2026-09-06T17:32:08.034336+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4ECG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16585, "util": 23}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T17:32:28.201505+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4ECG_s45", "pid": 2579194, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4ECG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4ECG_s45"], "started_at": "2026-09-06T17:32:28.201022+00:00", "smoke": false}

- 2026-09-06T17:32:29.348441+00:00 [job_start] {"job_id": "P20_P2_f2_A4ECG_s45", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T17:40:18.485804+00:00 [job_done] {"job_id": "P20_P2_f2_A4ECG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4ECG_s45/20260907_014018_fedavg_A4ECG_multiclass_s45_P20_P2_f2_A4ECG_s45", "best_round": 71}

- 2026-09-06T17:40:28.218238+00:00 [process_complete] {"job_id": "P20_P2_f2_A4ECG_s45", "seconds": 480}

- 2026-09-06T17:40:28.256767+00:00 [aggregate] {"completed": 28, "planned": 70}

- 2026-09-06T17:40:28.345010+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4SCG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 23384, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16585, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T17:40:48.490124+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4SCG_s46", "pid": 2583797, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4SCG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4SCG_s46"], "started_at": "2026-09-06T17:40:48.489572+00:00", "smoke": false}

- 2026-09-06T17:40:49.596422+00:00 [job_start] {"job_id": "P20_P2_f2_A4SCG_s46", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T17:48:40.242157+00:00 [job_done] {"job_id": "P20_P2_f2_A4SCG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4SCG_s46/20260907_014840_fedavg_A4SCG_multiclass_s46_P20_P2_f2_A4SCG_s46", "best_round": 72}

- 2026-09-06T17:48:48.502597+00:00 [process_complete] {"job_id": "P20_P2_f2_A4SCG_s46", "seconds": 480}

- 2026-09-06T17:48:48.540053+00:00 [aggregate] {"completed": 29, "planned": 70}

- 2026-09-06T17:48:48.629726+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f2_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12288, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5868, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T17:49:08.808289+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f2_A4ECG_s46", "pid": 2588306, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f2_A4ECG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f2_A4ECG_s46"], "started_at": "2026-09-06T17:49:08.807745+00:00", "smoke": false}

- 2026-09-06T17:49:09.919412+00:00 [job_start] {"job_id": "P20_P2_f2_A4ECG_s46", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T17:57:00.569882+00:00 [job_done] {"job_id": "P20_P2_f2_A4ECG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f2_A4ECG_s46/20260907_015700_fedavg_A4ECG_multiclass_s46_P20_P2_f2_A4ECG_s46", "best_round": 61}

- 2026-09-06T17:57:08.821290+00:00 [process_complete] {"job_id": "P20_P2_f2_A4ECG_s46", "seconds": 480}

- 2026-09-06T17:57:08.859664+00:00 [aggregate] {"completed": 30, "planned": 70}

- 2026-09-06T17:57:08.942042+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4SCG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 21164, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T17:57:29.092215+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4SCG_s42", "pid": 2592433, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4SCG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4SCG_s42"], "started_at": "2026-09-06T17:57:29.091691+00:00", "smoke": false}

- 2026-09-06T17:57:30.200304+00:00 [job_start] {"job_id": "P20_P2_f3_A4SCG_s42", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T18:05:13.095203+00:00 [job_done] {"job_id": "P20_P2_f3_A4SCG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4SCG_s42/20260907_020512_fedavg_A4SCG_multiclass_s42_P20_P2_f3_A4SCG_s42", "best_round": 124}

- 2026-09-06T18:05:19.104145+00:00 [process_complete] {"job_id": "P20_P2_f3_A4SCG_s42", "seconds": 470}

- 2026-09-06T18:05:19.142469+00:00 [aggregate] {"completed": 31, "planned": 70}

- 2026-09-06T18:05:19.223482+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4ECG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T18:05:39.384108+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4ECG_s42", "pid": 2596918, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4ECG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4ECG_s42"], "started_at": "2026-09-06T18:05:39.383589+00:00", "smoke": false}

- 2026-09-06T18:05:40.546633+00:00 [job_start] {"job_id": "P20_P2_f3_A4ECG_s42", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T18:13:32.792726+00:00 [job_done] {"job_id": "P20_P2_f3_A4ECG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4ECG_s42/20260907_021332_fedavg_A4ECG_multiclass_s42_P20_P2_f3_A4ECG_s42", "best_round": 139}

- 2026-09-06T18:13:39.396479+00:00 [process_complete] {"job_id": "P20_P2_f3_A4ECG_s42", "seconds": 480}

- 2026-09-06T18:13:39.434705+00:00 [aggregate] {"completed": 32, "planned": 70}

- 2026-09-06T18:13:39.519401+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4SCG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 88}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T18:13:59.680868+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4SCG_s43", "pid": 2601438, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4SCG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4SCG_s43"], "started_at": "2026-09-06T18:13:59.680376+00:00", "smoke": false}

- 2026-09-06T18:14:00.783713+00:00 [job_start] {"job_id": "P20_P2_f3_A4SCG_s43", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T18:21:47.725680+00:00 [job_done] {"job_id": "P20_P2_f3_A4SCG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4SCG_s43/20260907_022147_fedavg_A4SCG_multiclass_s43_P20_P2_f3_A4SCG_s43", "best_round": 155}

- 2026-09-06T18:21:49.693899+00:00 [process_complete] {"job_id": "P20_P2_f3_A4SCG_s43", "seconds": 470}

- 2026-09-06T18:21:49.732428+00:00 [aggregate] {"completed": 33, "planned": 70}

- 2026-09-06T18:21:49.816936+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4ECG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T18:22:09.971532+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4ECG_s43", "pid": 2605198, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4ECG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4ECG_s43"], "started_at": "2026-09-06T18:22:09.970903+00:00", "smoke": false}

- 2026-09-06T18:22:11.050969+00:00 [job_start] {"job_id": "P20_P2_f3_A4ECG_s43", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T18:30:04.547706+00:00 [job_done] {"job_id": "P20_P2_f3_A4ECG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4ECG_s43/20260907_023004_fedavg_A4ECG_multiclass_s43_P20_P2_f3_A4ECG_s43", "best_round": 72}

- 2026-09-06T18:30:09.983412+00:00 [process_complete] {"job_id": "P20_P2_f3_A4ECG_s43", "seconds": 480}

- 2026-09-06T18:30:10.020013+00:00 [aggregate] {"completed": 34, "planned": 70}

- 2026-09-06T18:30:10.105790+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4SCG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T18:30:30.263713+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4SCG_s44", "pid": 2609747, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4SCG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4SCG_s44"], "started_at": "2026-09-06T18:30:30.263246+00:00", "smoke": false}

- 2026-09-06T18:30:31.346463+00:00 [job_start] {"job_id": "P20_P2_f3_A4SCG_s44", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T18:38:16.805159+00:00 [job_done] {"job_id": "P20_P2_f3_A4SCG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4SCG_s44/20260907_023816_fedavg_A4SCG_multiclass_s44_P20_P2_f3_A4SCG_s44", "best_round": 90}

- 2026-09-06T18:38:20.275533+00:00 [process_complete] {"job_id": "P20_P2_f3_A4SCG_s44", "seconds": 470}

- 2026-09-06T18:38:20.313997+00:00 [aggregate] {"completed": 35, "planned": 70}

- 2026-09-06T18:38:20.401706+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4ECG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 94}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16559, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T18:38:40.564611+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4ECG_s44", "pid": 2614493, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4ECG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4ECG_s44"], "started_at": "2026-09-06T18:38:40.564127+00:00", "smoke": false}

- 2026-09-06T18:38:41.663895+00:00 [job_start] {"job_id": "P20_P2_f3_A4ECG_s44", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T18:46:36.241941+00:00 [job_done] {"job_id": "P20_P2_f3_A4ECG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4ECG_s44/20260907_024636_fedavg_A4ECG_multiclass_s44_P20_P2_f3_A4ECG_s44", "best_round": 87}

- 2026-09-06T18:46:40.576939+00:00 [process_complete] {"job_id": "P20_P2_f3_A4ECG_s44", "seconds": 480}

- 2026-09-06T18:46:40.615846+00:00 [aggregate] {"completed": 36, "planned": 70}

- 2026-09-06T18:46:40.699883+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4SCG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 2}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 99}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 16559, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T18:47:00.864145+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4SCG_s45", "pid": 2618122, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4SCG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4SCG_s45"], "started_at": "2026-09-06T18:47:00.863610+00:00", "smoke": false}

- 2026-09-06T18:47:01.970908+00:00 [job_start] {"job_id": "P20_P2_f3_A4SCG_s45", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T18:54:59.198172+00:00 [job_done] {"job_id": "P20_P2_f3_A4SCG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4SCG_s45/20260907_025458_fedavg_A4SCG_multiclass_s45_P20_P2_f3_A4SCG_s45", "best_round": 117}

- 2026-09-06T18:55:00.876324+00:00 [process_complete] {"job_id": "P20_P2_f3_A4SCG_s45", "seconds": 480}

- 2026-09-06T18:55:00.912923+00:00 [aggregate] {"completed": 37, "planned": 70}

- 2026-09-06T18:55:00.997169+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4ECG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 46}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12288, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T18:55:21.144588+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4ECG_s45", "pid": 2622326, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4ECG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4ECG_s45"], "started_at": "2026-09-06T18:55:21.144015+00:00", "smoke": false}

- 2026-09-06T18:55:22.251509+00:00 [job_start] {"job_id": "P20_P2_f3_A4ECG_s45", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:03:02.674834+00:00 [job_done] {"job_id": "P20_P2_f3_A4ECG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4ECG_s45/20260907_030302_fedavg_A4ECG_multiclass_s45_P20_P2_f3_A4ECG_s45", "best_round": 113}

- 2026-09-06T19:03:11.156644+00:00 [process_complete] {"job_id": "P20_P2_f3_A4ECG_s45", "seconds": 470}

- 2026-09-06T19:03:11.196652+00:00 [aggregate] {"completed": 38, "planned": 70}

- 2026-09-06T19:03:11.284932+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4SCG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 2}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23676, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T19:03:31.449829+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4SCG_s46", "pid": 2626287, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4SCG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4SCG_s46"], "started_at": "2026-09-06T19:03:31.449342+00:00", "smoke": false}

- 2026-09-06T19:03:32.557718+00:00 [job_start] {"job_id": "P20_P2_f3_A4SCG_s46", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:11:01.122329+00:00 [job_done] {"job_id": "P20_P2_f3_A4SCG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4SCG_s46/20260907_031100_fedavg_A4SCG_multiclass_s46_P20_P2_f3_A4SCG_s46", "best_round": 81}

- 2026-09-06T19:11:11.462455+00:00 [process_complete] {"job_id": "P20_P2_f3_A4SCG_s46", "seconds": 460}

- 2026-09-06T19:11:11.500773+00:00 [aggregate] {"completed": 39, "planned": 70}

- 2026-09-06T19:11:12.111907+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f3_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23676, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T19:11:32.273426+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f3_A4ECG_s46", "pid": 2630714, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f3_A4ECG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f3_A4ECG_s46"], "started_at": "2026-09-06T19:11:32.272902+00:00", "smoke": false}

- 2026-09-06T19:11:33.371584+00:00 [job_start] {"job_id": "P20_P2_f3_A4ECG_s46", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:19:04.278409+00:00 [job_done] {"job_id": "P20_P2_f3_A4ECG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f3_A4ECG_s46/20260907_031904_fedavg_A4ECG_multiclass_s46_P20_P2_f3_A4ECG_s46", "best_round": 100}

- 2026-09-06T19:19:12.285305+00:00 [process_complete] {"job_id": "P20_P2_f3_A4ECG_s46", "seconds": 460}

- 2026-09-06T19:19:12.324373+00:00 [aggregate] {"completed": 40, "planned": 70}

- 2026-09-06T19:19:12.411385+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4SCG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 2}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 97}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23676, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T19:19:32.569149+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4SCG_s42", "pid": 2635181, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4SCG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4SCG_s42"], "started_at": "2026-09-06T19:19:32.568666+00:00", "smoke": false}

- 2026-09-06T19:19:33.661247+00:00 [job_start] {"job_id": "P20_P2_f4_A4SCG_s42", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:27:06.992958+00:00 [job_done] {"job_id": "P20_P2_f4_A4SCG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4SCG_s42/20260907_032706_fedavg_A4SCG_multiclass_s42_P20_P2_f4_A4SCG_s42", "best_round": 103}

- 2026-09-06T19:27:12.580922+00:00 [process_complete] {"job_id": "P20_P2_f4_A4SCG_s42", "seconds": 460}

- 2026-09-06T19:27:12.609302+00:00 [aggregate] {"completed": 41, "planned": 70}

- 2026-09-06T19:27:12.683011+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4ECG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23676, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T19:27:32.843234+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4ECG_s42", "pid": 2639848, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4ECG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4ECG_s42"], "started_at": "2026-09-06T19:27:32.842720+00:00", "smoke": false}

- 2026-09-06T19:27:33.933297+00:00 [job_start] {"job_id": "P20_P2_f4_A4ECG_s42", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:35:23.582247+00:00 [job_done] {"job_id": "P20_P2_f4_A4ECG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4ECG_s42/20260907_033523_fedavg_A4ECG_multiclass_s42_P20_P2_f4_A4ECG_s42", "best_round": 110}

- 2026-09-06T19:35:32.855301+00:00 [process_complete] {"job_id": "P20_P2_f4_A4ECG_s42", "seconds": 480}

- 2026-09-06T19:35:32.893710+00:00 [aggregate] {"completed": 42, "planned": 70}

- 2026-09-06T19:35:32.975948+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4SCG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23676, "util": 99}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T19:35:53.133367+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4SCG_s43", "pid": 2644309, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4SCG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4SCG_s43"], "started_at": "2026-09-06T19:35:53.133084+00:00", "smoke": false}

- 2026-09-06T19:35:54.254818+00:00 [job_start] {"job_id": "P20_P2_f4_A4SCG_s43", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:43:35.969520+00:00 [job_done] {"job_id": "P20_P2_f4_A4SCG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4SCG_s43/20260907_034335_fedavg_A4SCG_multiclass_s43_P20_P2_f4_A4SCG_s43", "best_round": 71}

- 2026-09-06T19:43:43.145804+00:00 [process_complete] {"job_id": "P20_P2_f4_A4SCG_s43", "seconds": 470}

- 2026-09-06T19:43:43.183242+00:00 [aggregate] {"completed": 43, "planned": 70}

- 2026-09-06T19:43:43.269326+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4ECG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 206, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23676, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 14, "util": 0}]}

- 2026-09-06T19:44:03.431967+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4ECG_s43", "pid": 2647990, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4ECG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4ECG_s43"], "started_at": "2026-09-06T19:44:03.431428+00:00", "smoke": false}

- 2026-09-06T19:44:04.523149+00:00 [job_start] {"job_id": "P20_P2_f4_A4ECG_s43", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:51:52.459844+00:00 [job_done] {"job_id": "P20_P2_f4_A4ECG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4ECG_s43/20260907_035152_fedavg_A4ECG_multiclass_s43_P20_P2_f4_A4ECG_s43", "best_round": 75}

- 2026-09-06T19:51:53.443889+00:00 [process_complete] {"job_id": "P20_P2_f4_A4ECG_s43", "seconds": 470}

- 2026-09-06T19:51:53.474435+00:00 [aggregate] {"completed": 44, "planned": 70}

- 2026-09-06T19:51:53.556427+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4SCG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 43}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 20726, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 99}]}

- 2026-09-06T19:52:13.722743+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4SCG_s44", "pid": 2653127, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4SCG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4SCG_s44"], "started_at": "2026-09-06T19:52:13.722286+00:00", "smoke": false}

- 2026-09-06T19:52:14.845858+00:00 [job_start] {"job_id": "P20_P2_f4_A4SCG_s44", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T19:59:58.185209+00:00 [job_done] {"job_id": "P20_P2_f4_A4SCG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4SCG_s44/20260907_035957_fedavg_A4SCG_multiclass_s44_P20_P2_f4_A4SCG_s44", "best_round": 88}

- 2026-09-06T20:00:03.734657+00:00 [process_complete] {"job_id": "P20_P2_f4_A4SCG_s44", "seconds": 470}

- 2026-09-06T20:00:03.773062+00:00 [aggregate] {"completed": 45, "planned": 70}

- 2026-09-06T20:00:03.857662+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4ECG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18639, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3486, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 98}]}

- 2026-09-06T20:00:24.014446+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4ECG_s44", "pid": 2658089, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4ECG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4ECG_s44"], "started_at": "2026-09-06T20:00:24.013934+00:00", "smoke": false}

- 2026-09-06T20:00:25.118516+00:00 [job_start] {"job_id": "P20_P2_f4_A4ECG_s44", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:07:53.848527+00:00 [job_done] {"job_id": "P20_P2_f4_A4ECG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4ECG_s44/20260907_040753_fedavg_A4ECG_multiclass_s44_P20_P2_f4_A4ECG_s44", "best_round": 88}

- 2026-09-06T20:08:04.026641+00:00 [process_complete] {"job_id": "P20_P2_f4_A4ECG_s44", "seconds": 460}

- 2026-09-06T20:08:04.065029+00:00 [aggregate] {"completed": 46, "planned": 70}

- 2026-09-06T20:08:04.148287+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4SCG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 2296, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 80}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18639, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 0}]}

- 2026-09-06T20:08:24.313651+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4SCG_s45", "pid": 2665270, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4SCG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4SCG_s45"], "started_at": "2026-09-06T20:08:24.313197+00:00", "smoke": false}

- 2026-09-06T20:08:25.435284+00:00 [job_start] {"job_id": "P20_P2_f4_A4SCG_s45", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:15:40.336906+00:00 [job_done] {"job_id": "P20_P2_f4_A4SCG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4SCG_s45/20260907_041540_fedavg_A4SCG_multiclass_s45_P20_P2_f4_A4SCG_s45", "best_round": 111}

- 2026-09-06T20:15:44.325390+00:00 [process_complete] {"job_id": "P20_P2_f4_A4SCG_s45", "seconds": 440}

- 2026-09-06T20:15:44.377411+00:00 [aggregate] {"completed": 47, "planned": 70}

- 2026-09-06T20:15:44.729523+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4ECG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18639, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 98}]}

- 2026-09-06T20:16:04.890298+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4ECG_s45", "pid": 2672251, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4ECG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4ECG_s45"], "started_at": "2026-09-06T20:16:04.889779+00:00", "smoke": false}

- 2026-09-06T20:16:06.001565+00:00 [job_start] {"job_id": "P20_P2_f4_A4ECG_s45", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:23:27.020997+00:00 [job_done] {"job_id": "P20_P2_f4_A4ECG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4ECG_s45/20260907_042326_fedavg_A4ECG_multiclass_s45_P20_P2_f4_A4ECG_s45", "best_round": 111}

- 2026-09-06T20:23:34.901307+00:00 [process_complete] {"job_id": "P20_P2_f4_A4ECG_s45", "seconds": 450}

- 2026-09-06T20:23:34.939450+00:00 [aggregate] {"completed": 48, "planned": 70}

- 2026-09-06T20:23:35.033195+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4SCG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 100}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 97}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 21164, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 98}]}

- 2026-09-06T20:23:55.202204+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4SCG_s46", "pid": 2678111, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4SCG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4SCG_s46"], "started_at": "2026-09-06T20:23:55.201723+00:00", "smoke": false}

- 2026-09-06T20:23:56.318516+00:00 [job_start] {"job_id": "P20_P2_f4_A4SCG_s46", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:31:32.930747+00:00 [job_done] {"job_id": "P20_P2_f4_A4SCG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4SCG_s46/20260907_043132_fedavg_A4SCG_multiclass_s46_P20_P2_f4_A4SCG_s46", "best_round": 88}

- 2026-09-06T20:31:35.214253+00:00 [process_complete] {"job_id": "P20_P2_f4_A4SCG_s46", "seconds": 460}

- 2026-09-06T20:31:35.251384+00:00 [aggregate] {"completed": 49, "planned": 70}

- 2026-09-06T20:31:35.343517+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P2_f4_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 99}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 6082, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 98}]}

- 2026-09-06T20:31:55.497454+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P2_f4_A4ECG_s46", "pid": 2685008, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P2_f4_A4ECG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P2_f4_A4ECG_s46"], "started_at": "2026-09-06T20:31:55.497206+00:00", "smoke": false}

- 2026-09-06T20:31:56.595294+00:00 [job_start] {"job_id": "P20_P2_f4_A4ECG_s46", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:39:44.879523+00:00 [job_done] {"job_id": "P20_P2_f4_A4ECG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P2_f4_A4ECG_s46/20260907_043944_fedavg_A4ECG_multiclass_s46_P20_P2_f4_A4ECG_s46", "best_round": 104}

- 2026-09-06T20:39:55.509780+00:00 [process_complete] {"job_id": "P20_P2_f4_A4ECG_s46", "seconds": 480}

- 2026-09-06T20:39:55.548895+00:00 [aggregate] {"completed": 50, "planned": 70}

- 2026-09-06T20:39:55.637716+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4SCG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 97}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 0}]}

- 2026-09-06T20:40:15.801940+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4SCG_s42", "pid": 2691136, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4SCG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4SCG_s42"], "started_at": "2026-09-06T20:40:15.801391+00:00", "smoke": false}

- 2026-09-06T20:40:16.876000+00:00 [job_start] {"job_id": "P20_P1_f-1_A4SCG_s42", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:44:23.181525+00:00 [job_done] {"job_id": "P20_P1_f-1_A4SCG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4SCG_s42/20260907_044422_fedavg_A4SCG_multiclass_s42_P20_P1_f-1_A4SCG_s42", "best_round": 132}

- 2026-09-06T20:44:25.808882+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4SCG_s42", "seconds": 250}

- 2026-09-06T20:44:25.846662+00:00 [aggregate] {"completed": 51, "planned": 70}

- 2026-09-06T20:44:25.935254+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4ECG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 99}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 99}]}

- 2026-09-06T20:44:46.097816+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4ECG_s42", "pid": 2694349, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4ECG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4ECG_s42"], "started_at": "2026-09-06T20:44:46.097277+00:00", "smoke": false}

- 2026-09-06T20:44:47.167109+00:00 [job_start] {"job_id": "P20_P1_f-1_A4ECG_s42", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:48:53.520617+00:00 [job_done] {"job_id": "P20_P1_f-1_A4ECG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4ECG_s42/20260907_044853_fedavg_A4ECG_multiclass_s42_P20_P1_f-1_A4ECG_s42", "best_round": 118}

- 2026-09-06T20:48:56.104867+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4ECG_s42", "seconds": 250}

- 2026-09-06T20:48:56.132742+00:00 [aggregate] {"completed": 52, "planned": 70}

- 2026-09-06T20:48:56.216065+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4SCG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 60}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 98}]}

- 2026-09-06T20:49:16.377579+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4SCG_s43", "pid": 2697544, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4SCG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4SCG_s43"], "started_at": "2026-09-06T20:49:16.376974+00:00", "smoke": false}

- 2026-09-06T20:49:17.468122+00:00 [job_start] {"job_id": "P20_P1_f-1_A4SCG_s43", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:53:22.833041+00:00 [job_done] {"job_id": "P20_P1_f-1_A4SCG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4SCG_s43/20260907_045322_fedavg_A4SCG_multiclass_s43_P20_P1_f-1_A4SCG_s43", "best_round": 152}

- 2026-09-06T20:53:26.384424+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4SCG_s43", "seconds": 250}

- 2026-09-06T20:53:26.422780+00:00 [aggregate] {"completed": 53, "planned": 70}

- 2026-09-06T20:53:26.504612+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4ECG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 0}]}

- 2026-09-06T20:53:46.663106+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4ECG_s43", "pid": 2700690, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4ECG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4ECG_s43"], "started_at": "2026-09-06T20:53:46.662560+00:00", "smoke": false}

- 2026-09-06T20:53:47.738842+00:00 [job_start] {"job_id": "P20_P1_f-1_A4ECG_s43", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T20:57:58.251557+00:00 [job_done] {"job_id": "P20_P1_f-1_A4ECG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4ECG_s43/20260907_045757_fedavg_A4ECG_multiclass_s43_P20_P1_f-1_A4ECG_s43", "best_round": 162}

- 2026-09-06T20:58:06.670371+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4ECG_s43", "seconds": 260}

- 2026-09-06T20:58:06.707470+00:00 [aggregate] {"completed": 54, "planned": 70}

- 2026-09-06T20:58:06.801263+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4SCG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 19077, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 99}]}

- 2026-09-06T20:58:26.962731+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4SCG_s44", "pid": 2705672, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4SCG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4SCG_s44"], "started_at": "2026-09-06T20:58:26.962275+00:00", "smoke": false}

- 2026-09-06T20:58:28.023569+00:00 [job_start] {"job_id": "P20_P1_f-1_A4SCG_s44", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:02:25.618298+00:00 [job_done] {"job_id": "P20_P1_f-1_A4SCG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4SCG_s44/20260907_050225_fedavg_A4SCG_multiclass_s44_P20_P1_f-1_A4SCG_s44", "best_round": 129}

- 2026-09-06T21:02:26.968615+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4SCG_s44", "seconds": 240}

- 2026-09-06T21:02:27.007255+00:00 [aggregate] {"completed": 55, "planned": 70}

- 2026-09-06T21:02:27.090880+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4ECG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18798, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3488, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 99}]}

- 2026-09-06T21:02:47.251348+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4ECG_s44", "pid": 2709964, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4ECG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4ECG_s44"], "started_at": "2026-09-06T21:02:47.250835+00:00", "smoke": false}

- 2026-09-06T21:02:48.325039+00:00 [job_start] {"job_id": "P20_P1_f-1_A4ECG_s44", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:07:03.091300+00:00 [job_done] {"job_id": "P20_P1_f-1_A4ECG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4ECG_s44/20260907_050702_fedavg_A4ECG_multiclass_s44_P20_P1_f-1_A4ECG_s44", "best_round": 159}

- 2026-09-06T21:07:07.258349+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4ECG_s44", "seconds": 260}

- 2026-09-06T21:07:07.297433+00:00 [aggregate] {"completed": 56, "planned": 70}

- 2026-09-06T21:07:07.379831+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4SCG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18798, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3488, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 99}]}

- 2026-09-06T21:07:27.545684+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4SCG_s45", "pid": 2714198, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4SCG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4SCG_s45"], "started_at": "2026-09-06T21:07:27.545183+00:00", "smoke": false}

- 2026-09-06T21:07:28.645883+00:00 [job_start] {"job_id": "P20_P1_f-1_A4SCG_s45", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:11:29.372819+00:00 [job_done] {"job_id": "P20_P1_f-1_A4SCG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4SCG_s45/20260907_051129_fedavg_A4SCG_multiclass_s45_P20_P1_f-1_A4SCG_s45", "best_round": 129}

- 2026-09-06T21:11:37.552257+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4SCG_s45", "seconds": 250}

- 2026-09-06T21:11:37.593634+00:00 [aggregate] {"completed": 57, "planned": 70}

- 2026-09-06T21:11:37.680412+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4ECG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 97}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18798, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3488, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5950, "util": 0}]}

- 2026-09-06T21:11:57.841343+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4ECG_s45", "pid": 2717186, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4ECG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4ECG_s45"], "started_at": "2026-09-06T21:11:57.841060+00:00", "smoke": false}

- 2026-09-06T21:11:58.930705+00:00 [job_start] {"job_id": "P20_P1_f-1_A4ECG_s45", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:16:02.545322+00:00 [job_done] {"job_id": "P20_P1_f-1_A4ECG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4ECG_s45/20260907_051602_fedavg_A4ECG_multiclass_s45_P20_P1_f-1_A4ECG_s45", "best_round": 127}

- 2026-09-06T21:16:07.848353+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4ECG_s45", "seconds": 250}

- 2026-09-06T21:16:07.892168+00:00 [aggregate] {"completed": 58, "planned": 70}

- 2026-09-06T21:16:07.979901+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4SCG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6560, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 18798, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3488, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 2104, "util": 15}]}

- 2026-09-06T21:16:28.141581+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4SCG_s46", "pid": 2720889, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4SCG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4SCG_s46"], "started_at": "2026-09-06T21:16:28.141017+00:00", "smoke": false}

- 2026-09-06T21:16:29.210053+00:00 [job_start] {"job_id": "P20_P1_f-1_A4SCG_s46", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:20:33.484284+00:00 [job_done] {"job_id": "P20_P1_f-1_A4SCG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4SCG_s46/20260907_052033_fedavg_A4SCG_multiclass_s46_P20_P1_f-1_A4SCG_s46", "best_round": 114}

- 2026-09-06T21:20:38.148137+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4SCG_s46", "seconds": 250}

- 2026-09-06T21:20:38.176891+00:00 [aggregate] {"completed": 59, "planned": 70}

- 2026-09-06T21:20:38.253426+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P1_f-1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 97}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 14501, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3488, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 0}]}

- 2026-09-06T21:20:58.422165+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P1_f-1_A4ECG_s46", "pid": 2724922, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P1_f-1_A4ECG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P1_f-1_A4ECG_s46"], "started_at": "2026-09-06T21:20:58.421541+00:00", "smoke": false}

- 2026-09-06T21:20:59.502609+00:00 [job_start] {"job_id": "P20_P1_f-1_A4ECG_s46", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:25:03.457138+00:00 [job_done] {"job_id": "P20_P1_f-1_A4ECG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P1_f-1_A4ECG_s46/20260907_052503_fedavg_A4ECG_multiclass_s46_P20_P1_f-1_A4ECG_s46", "best_round": 116}

- 2026-09-06T21:25:08.429201+00:00 [process_complete] {"job_id": "P20_P1_f-1_A4ECG_s46", "seconds": 250}

- 2026-09-06T21:25:08.467986+00:00 [aggregate] {"completed": 60, "planned": 70}

- 2026-09-06T21:25:08.553271+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4SCG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 5936, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3488, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 11}]}

- 2026-09-06T21:25:28.779672+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4SCG_s42", "pid": 2729312, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4SCG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4SCG_s42"], "started_at": "2026-09-06T21:25:28.779169+00:00", "smoke": false}

- 2026-09-06T21:25:29.893942+00:00 [job_start] {"job_id": "P20_P3_f-1_A4SCG_s42", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:29:29.490750+00:00 [job_done] {"job_id": "P20_P3_f-1_A4SCG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4SCG_s42/20260907_052929_fedavg_A4SCG_multiclass_s42_P20_P3_f-1_A4SCG_s42", "best_round": 129}

- 2026-09-06T21:29:38.786565+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4SCG_s42", "seconds": 250}

- 2026-09-06T21:29:38.823719+00:00 [aggregate] {"completed": 61, "planned": 70}

- 2026-09-06T21:29:38.905657+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4ECG_s42", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 85}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 20882, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5054, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 0}]}

- 2026-09-06T21:29:59.070104+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4ECG_s42", "pid": 2733075, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4ECG_s42.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4ECG_s42"], "started_at": "2026-09-06T21:29:59.069584+00:00", "smoke": false}

- 2026-09-06T21:30:00.170138+00:00 [job_start] {"job_id": "P20_P3_f-1_A4ECG_s42", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:33:59.016210+00:00 [job_done] {"job_id": "P20_P3_f-1_A4ECG_s42", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4ECG_s42/20260907_053358_fedavg_A4ECG_multiclass_s42_P20_P3_f-1_A4ECG_s42", "best_round": 131}

- 2026-09-06T21:34:09.077086+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4ECG_s42", "seconds": 250}

- 2026-09-06T21:34:09.116847+00:00 [aggregate] {"completed": 62, "planned": 70}

- 2026-09-06T21:34:09.202155+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4SCG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 2486, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 20882, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5054, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 99}]}

- 2026-09-06T21:34:29.371792+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4SCG_s43", "pid": 2735793, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4SCG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4SCG_s43"], "started_at": "2026-09-06T21:34:29.371249+00:00", "smoke": false}

- 2026-09-06T21:34:30.509439+00:00 [job_start] {"job_id": "P20_P3_f-1_A4SCG_s43", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:38:34.506355+00:00 [job_done] {"job_id": "P20_P3_f-1_A4SCG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4SCG_s43/20260907_053834_fedavg_A4SCG_multiclass_s43_P20_P3_f-1_A4SCG_s43", "best_round": 156}

- 2026-09-06T21:38:39.378743+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4SCG_s43", "seconds": 250}

- 2026-09-06T21:38:39.417733+00:00 [aggregate] {"completed": 63, "planned": 70}

- 2026-09-06T21:38:39.501909+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4ECG_s43", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 99}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 20882, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5054, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 81}]}

- 2026-09-06T21:39:00.827842+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4ECG_s43", "pid": 2738160, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4ECG_s43.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4ECG_s43"], "started_at": "2026-09-06T21:39:00.827226+00:00", "smoke": false}

- 2026-09-06T21:39:01.921820+00:00 [job_start] {"job_id": "P20_P3_f-1_A4ECG_s43", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:43:11.178742+00:00 [job_done] {"job_id": "P20_P3_f-1_A4ECG_s43", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4ECG_s43/20260907_054310_fedavg_A4ECG_multiclass_s43_P20_P3_f-1_A4ECG_s43", "best_round": 167}

- 2026-09-06T21:43:20.835288+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4ECG_s43", "seconds": 260}

- 2026-09-06T21:43:20.865993+00:00 [aggregate] {"completed": 64, "planned": 70}

- 2026-09-06T21:43:20.950779+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4SCG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 99}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 20882, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5054, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 0}]}

- 2026-09-06T21:43:42.263338+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4SCG_s44", "pid": 2740685, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4SCG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4SCG_s44"], "started_at": "2026-09-06T21:43:42.262802+00:00", "smoke": false}

- 2026-09-06T21:43:43.332001+00:00 [job_start] {"job_id": "P20_P3_f-1_A4SCG_s44", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:47:46.360588+00:00 [job_done] {"job_id": "P20_P3_f-1_A4SCG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4SCG_s44/20260907_054746_fedavg_A4SCG_multiclass_s44_P20_P3_f-1_A4SCG_s44", "best_round": 175}

- 2026-09-06T21:47:52.269976+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4SCG_s44", "seconds": 250}

- 2026-09-06T21:47:52.308225+00:00 [aggregate] {"completed": 65, "planned": 70}

- 2026-09-06T21:47:52.401208+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4ECG_s44", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 21162, "util": 0}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12288, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5054, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 1096, "util": 0}]}

- 2026-09-06T21:48:12.569358+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4ECG_s44", "pid": 2743952, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4ECG_s44.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4ECG_s44"], "started_at": "2026-09-06T21:48:12.568753+00:00", "smoke": false}

- 2026-09-06T21:48:13.663011+00:00 [job_start] {"job_id": "P20_P3_f-1_A4ECG_s44", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:52:15.021399+00:00 [job_done] {"job_id": "P20_P3_f-1_A4ECG_s44", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4ECG_s44/20260907_055214_fedavg_A4ECG_multiclass_s44_P20_P3_f-1_A4ECG_s44", "best_round": 129}

- 2026-09-06T21:52:22.576405+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4ECG_s44", "seconds": 250}

- 2026-09-06T21:52:22.614103+00:00 [aggregate] {"completed": 66, "planned": 70}

- 2026-09-06T21:52:22.704404+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4SCG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12288, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 5054, "util": 100}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 99}]}

- 2026-09-06T21:52:42.870640+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4SCG_s45", "pid": 2746655, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4SCG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4SCG_s45"], "started_at": "2026-09-06T21:52:42.870099+00:00", "smoke": false}

- 2026-09-06T21:52:43.958404+00:00 [job_start] {"job_id": "P20_P3_f-1_A4SCG_s45", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T21:56:53.399848+00:00 [job_done] {"job_id": "P20_P3_f-1_A4SCG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4SCG_s45/20260907_055653_fedavg_A4SCG_multiclass_s45_P20_P3_f-1_A4SCG_s45", "best_round": 129}

- 2026-09-06T21:57:02.877650+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4SCG_s45", "seconds": 260}

- 2026-09-06T21:57:02.918759+00:00 [aggregate] {"completed": 67, "planned": 70}

- 2026-09-06T21:57:03.005152+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4ECG_s45", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 98}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28164, "util": 98}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 12288, "util": 0}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 0}]}

- 2026-09-06T21:57:23.167184+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4ECG_s45", "pid": 2749380, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4ECG_s45.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4ECG_s45"], "started_at": "2026-09-06T21:57:23.166576+00:00", "smoke": false}

- 2026-09-06T21:57:24.260986+00:00 [job_start] {"job_id": "P20_P3_f-1_A4ECG_s45", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T22:01:31.134426+00:00 [job_done] {"job_id": "P20_P3_f-1_A4ECG_s45", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4ECG_s45/20260907_060130_fedavg_A4ECG_multiclass_s45_P20_P3_f-1_A4ECG_s45", "best_round": 108}

- 2026-09-06T22:01:33.174710+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4ECG_s45", "seconds": 250}

- 2026-09-06T22:01:33.214995+00:00 [aggregate] {"completed": 68, "planned": 70}

- 2026-09-06T22:01:33.298911+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4SCG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 28162, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23374, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 6368, "util": 98}]}

- 2026-09-06T22:01:53.447939+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4SCG_s46", "pid": 2752383, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4SCG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4SCG_s46"], "started_at": "2026-09-06T22:01:53.447352+00:00", "smoke": false}

- 2026-09-06T22:01:54.545023+00:00 [job_start] {"job_id": "P20_P3_f-1_A4SCG_s46", "variant": "A4SCG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T22:05:48.209480+00:00 [job_done] {"job_id": "P20_P3_f-1_A4SCG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4SCG_s46/20260907_060547_fedavg_A4SCG_multiclass_s46_P20_P3_f-1_A4SCG_s46", "best_round": 120}

- 2026-09-06T22:05:53.453827+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4SCG_s46", "seconds": 240}

- 2026-09-06T22:05:53.493454+00:00 [aggregate] {"completed": 69, "planned": 70}

- 2026-09-06T22:05:53.577313+00:00 [waiting_for_idle_gpu] {"job_id": "P20_P3_f-1_A4ECG_s46", "gpu_status": [{"index": 0, "uuid": "GPU-fbfc1b89-2680-d4b5-04b5-9db31800e6d8", "mem": 6122, "util": 0}, {"index": 1, "uuid": "GPU-05747b13-1db7-692e-fd4a-1c9199506713", "mem": 27882, "util": 100}, {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, {"index": 3, "uuid": "GPU-2b2f5f48-0372-f53b-a749-a38d509792be", "mem": 23374, "util": 100}, {"index": 4, "uuid": "GPU-0f45a1a6-1835-574e-a4da-a2690ef38a3c", "mem": 3494, "util": 99}, {"index": 5, "uuid": "GPU-2f8a3bd2-ff9c-8b13-a517-3f484dc8064e", "mem": 5930, "util": 0}]}

- 2026-09-06T22:06:13.734098+00:00 [launch] {"status": "RUNNING", "job_id": "P20_P3_f-1_A4ECG_s46", "pid": 2754900, "supervisor_pid": 2359507, "gpu": {"index": 2, "uuid": "GPU-6774c0d7-7b30-c9da-5cf8-1ccb9fc076b4", "mem": 14, "util": 0}, "log": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/logs/P20_P3_f-1_A4ECG_s46.log", "command": ["/home/shaokun/FL-FD/.venv/bin/python", "-B", "-u", "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/scripts/run_job.py", "--job-id", "P20_P3_f-1_A4ECG_s46"], "started_at": "2026-09-06T22:06:13.733566+00:00", "smoke": false}

- 2026-09-06T22:06:14.820183+00:00 [job_start] {"job_id": "P20_P3_f-1_A4ECG_s46", "variant": "A4ECG", "rounds": 200, "source_manifest": "3ad3212f3b9c19056528b3c5226e72cb10eec5088ff4782aa3b4a06edc805c0b", "gpu": "NVIDIA L20"}

- 2026-09-06T22:10:20.914651+00:00 [job_done] {"job_id": "P20_P3_f-1_A4ECG_s46", "run_dir": "/home/shaokun/FL-FD/papers/upfall_spectral_fl/experiments/phase20_stage_conditioned/runs/P20_P3_f-1_A4ECG_s46/20260907_061020_fedavg_A4ECG_multiclass_s46_P20_P3_f-1_A4ECG_s46", "best_round": 132}

- 2026-09-06T22:10:23.741180+00:00 [process_complete] {"job_id": "P20_P3_f-1_A4ECG_s46", "seconds": 250}

- 2026-09-06T22:10:23.776809+00:00 [aggregate] {"completed": 70, "planned": 70}

- 2026-09-06T22:10:23.781804+00:00 [supervisor_complete] {"formal_runs": 70}
