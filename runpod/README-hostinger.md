# Hostinger GPU instance

Hostinger GPU storage is temporary: deleting the instance (or running out of credit)
destroys it. So:

1. Deploy: RTX PRO 6000, 16 cores / 32 GB / 300 GB, Ubuntu 24.04, your SSH key (and the
   training server's key if you want it to drive the run).
2. On the instance (as root):
   ```bash
   mkdir -p /workspace && cd /workspace
   # keys: hidden prompts, see README "Run on RunPod" step 3
   set -a; . /workspace/.env; set +a
   git -c credential.helper='!f() { echo username=x-access-token; echo "password=${GITHUB_TOKEN}"; }; f' \
     clone https://github.com/medh767/medhanta-construction-cv-model.git /workspace/eaacs-ppe
   bash /workspace/eaacs-ppe/runpod/setup.sh --no-data
   tmux new -s work
   NO_AUTOSTOP=0 bash /workspace/eaacs-ppe/runpod/run_large.sh
   ```
3. Results are PULLED by the training server every 15 minutes (small files only: best
   weights, eval, noise reports, logs), so nothing is lost if the instance goes.
4. When `runs/ALL_STAGES_ENDED` appears and the last pull is done: delete the instance in
   hPanel (there is no self-stop API, and an idle instance still costs credits).
