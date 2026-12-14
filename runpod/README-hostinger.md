# Hostinger GPU instance

Hostinger GPU storage is temporary: deleting the instance (or running out of credit)
destroys it. So results are pulled to the training server while the run goes.

1. Deploy: RTX PRO 6000, 16 cores / 32 GB / 300 GB, Ubuntu 24.04 **with NVIDIA drivers**,
   your SSH key and the training server's key (the puller logs in with it).
2. On the instance (as root): keys, clone and setup as in README "Run on the GPU box"
   steps 1-2. `setup.sh` stops if `nvidia-smi` is missing or the driver is older than 570,
   and adds a 16 GB swap file (32 GB RAM is tight with 12 data workers).
3. On the training server, the pull cron (every 15 min; small files only, never images):
   ```bash
   mkdir -p /root/eaacs-ppe-results
   ( crontab -l 2>/dev/null; echo '*/15 * * * * flock -n /tmp/eaacs-pull.lock /root/eaacs-ppe/scripts/pull_results.sh root@<gpu-ip> <port> <run> >> /root/eaacs-ppe-results/<run>.pull.log 2>&1' ) | crontab -
   ```
   It writes `/root/eaacs-ppe-results/<run>/ALERT` when the run failed, finished, waits at a
   gate, or its heartbeat / log is older than 30 min.
4. Start the run in tmux: `tmux new -s work`, then `bash /workspace/eaacs-ppe/runpod/run_large.sh`.
5. **GO gate**: after preflight and the smoke stage the run writes `runs/PREFLIGHT_READY` and
   waits (no GPU work, the box still costs $0.78/h). Check the pulled `runs/preflight/`,
   `runs/audit/` and `runs/smoke/estimate.txt`, then
   `ssh -p <port> root@<gpu-ip> touch /workspace/runs/GO`
   (or `RECHECK` after a pushed config fix, or `ABORT`).
6. Markers in `/workspace/runs/`: `HEARTBEAT` (every 5 min: stage, GPU use), `STAGE`,
   `.stages/<stage>.done`, `PREFLIGHT_READY`, `NOISE_DECISION_NEEDED`, and at the end
   `RUN_DONE` or `RUN_FAILED` (`stage=<name> code=<exit code>`). After `RUN_FAILED`: fix,
   rerun the same command; finished stages are skipped and training resumes from `last.ckpt`.
7. When `RUN_DONE` appears and the last pull is done: delete the instance in hPanel
   (there is no self-stop API, and an idle instance still costs credits). Remove the cron line.
