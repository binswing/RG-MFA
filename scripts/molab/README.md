# Training on molab

molab (marimo's cloud notebooks) gives a much larger GPU than the laptops or Kaggle, for free. These files turn a molab
notebook into a training machine for RG-MFA:

| File | What it does |
| --- | --- |
| `install.py` | installs the repo and its pinned packages but keeps molab's own torch build; fails if torch's version or CUDA build changes, or if Pillow/OpenCV/numpy differ from `requirements-lock.txt` |
| `check_env.py` | records the machine, checks the suite fingerprint against the laptops' value (protocol §2), runs a few ResNet-18 AMP steps on the GPU |
| `job.py` | starts, shows and stops a long command as a background job that outlives the cell and the closed tab |
| `../hf_runs.py` | stores a finished run in `DL-261/rgmfa-runs` (one commit, never overwrites); `run_matrix.py --hf-repo` calls it after every run |

## What molab is like

Measured by the team's LiDAR project on 13–18 Nov 2026. Re-check with `check_env.py` in cell 4.

| | |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell, 96 GB, compute capability 12.0 (sm_120) |
| CPU / RAM | 20 CPUs, 160 GiB |
| Software | Python 3.13 in `/tmp/uv-venv`, rebuilt every session; torch 2.11.0+cu130 preinstalled. The team pin (torch 2.14.1+cu126) has no sm_120 kernels, so molab keeps its own torch |
| Session | at most 12 h; a background job keeps the session alive when the tab is closed |
| Disk | nothing survives a new session, not `/tmp` and not `storage/`. So every session clones, installs and downloads again, and every finished run goes to Hugging Face at once |

Only these differ from a laptop run: `data.root` (the images are in `/tmp`) and `data.num_workers`. Both are recorded in
each run's `meta.json`, together with the GPU, torch and CUDA versions. Batch size, AMP, epochs and every other setting
stay as in the configs.

## Secrets (once)

In molab, open the notebook's secrets panel and add two secrets with exactly these names:

| Secret | How to make it |
| --- | --- |
| `GITHUB_TOKEN` | GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. Resource owner `binswing`; Repository access "Only select repositories" → `RG-MFA`; Repository permissions → Contents: Read-only. The value starts with `github_pat_` and is shown only once |
| `HF_TOKEN` | huggingface.co → Settings → Access Tokens → Create new token → Fine-grained, with write access to the repo `DL-261/rgmfa-runs` (or Write type). The value starts with `hf_` |

Restart the notebook after adding or changing a secret: a running notebook keeps the old values. molab never needs write
access to GitHub. Results go to Hugging Face, and a laptop commits the small files.

## The cells

Paste each block into its own cell. Cells 1 to 4 rarely change (cell 2 last changed on 01/12). Cell 5 holds the
current task, and cell 6 shows how far it has got. `tests/test_molab_cells.py` runs these exact cells through marimo, so copy them unchanged.

```python
# cell 1: setup. Runs once per session. Needs the molab secrets GITHUB_TOKEN and HF_TOKEN (see "Secrets").
import hashlib, os, shlex, subprocess, sys, urllib.error, urllib.request

TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
SECRETS = [os.environ.get(name, "").strip() for name in ("GITHUB_TOKEN", "HF_TOKEN")]
REPO = "/tmp/RG-MFA"                                 # the clone (gone with the session)
DATA = "/tmp/rgmfa-data"                             # the images, downloaded again every session (cell 4)
PY = shlex.quote(sys.executable)                     # the notebook's own Python, so the scripts see its packages
JOBS = shlex.quote(os.path.abspath("storage/jobs"))  # background job logs (also gone with the session)

def hide(text):  # the secrets are never printed
    for secret in SECRETS:
        if secret:
            text = text.replace(secret, "***")
    return text

def sh(cmd, cwd=None):
    """Run a shell command, print its output while it runs, and return its exit code (None if not run)."""
    if cwd and not os.path.isdir(cwd):
        print(f"not run: {cwd} does not exist (did the clone in cell 1 fail?)")
        return None
    print(hide(f"$ {cmd}"), flush=True)
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, text=True, errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(hide(line), end="", flush=True)
    if proc.wait() != 0:
        print(f"[exit code {proc.returncode}]")
    return proc.returncode

def github(path):
    request = urllib.request.Request("https://api.github.com" + path,
                                     headers={"Authorization": "Bearer " + TOKEN, "User-Agent": "python"})
    try:
        return urllib.request.urlopen(request).status
    except urllib.error.HTTPError as err:
        return err.code

print("GitHub token length:", len(TOKEN), "| starts with:", TOKEN[:4] or "(empty)",
      "| fingerprint:", hashlib.sha256(TOKEN.encode()).hexdigest()[:8])  # changes whenever the secret's value changes
print("GitHub accepts the token:", github("/user"), "(200 = yes, 401 = no)")
print("token can read the repo: ", github("/repos/binswing/RG-MFA"), "(200 = yes, 404 = no)")
print("HF_TOKEN is set:", bool(SECRETS[1]))

if not os.path.isdir(REPO):
    sh(f"git clone https://x-access-token:{TOKEN}@github.com/binswing/RG-MFA.git {REPO}")
```

```python
# cell 2: fetch the newest code. Run it whenever Claude says "pull", then run cell 5 again yourself. The clone only
# holds the team's code, so it is set to origin/master as it is: a file left in the way is replaced, and a pull can no
# longer fail on one (molab, 30/11: a failed git pull left job 02 on the old code).
sh("git fetch origin && git reset --hard origin/master", cwd=REPO)
```

```python
# cell 3: install the packages (1 to 2 minutes). Needed once per session.
INSTALLED = sh(f"{PY} scripts/molab/install.py", cwd=REPO) == 0
```

```python
# cell 4: the data and the checks (2 to 3 minutes). Needed once per session: downloads the pinned RESISC45 zip into
# /tmp, checks the sha256 of every image, the suite fingerprint and the GPU.
DATA_OK = False
if not INSTALLED:
    print("not run: the install in cell 3 failed")
else:
    DATA_OK = (sh(f"{PY} scripts/download_data.py --out {DATA}", cwd=REPO) == 0
               and sh(f"{PY} scripts/verify_data.py --root {DATA}/NWPU-RESISC45", cwd=REPO) == 0
               and sh(f"{PY} scripts/molab/check_env.py --root {DATA}/NWPU-RESISC45", cwd=REPO) == 0)
```

```python
# cell 5: the current task. Now (job 05): the FINAL TEST EVALUATION. The test suite (about 1 minute), then one background
# job: first a rehearsal, which scores P_seed42 on validation and must reproduce the committed result, then each of the
# 21 frozen runs once on the test split. If the rehearsal fails, the test split is not touched.
# Each result is stored on Hugging Face under molab/<run>/ as soon as its run is scored. No score is printed. Whenever
# cell 6 says "not running" before the job has ended with exit code 0, run this cell again: the stored runs are skipped,
# so no run is scored twice. When it has ended, download the notebook as 05_test_21_runs.ipynb.
# The job starts only on the code of origin/master, which holds the design freeze.
TEST = (f"{PY} scripts/run_test.py --runs-dir /tmp/rgmfa-test --data-root {DATA}/NWPU-RESISC45 --workers 16 "
        f"--hf-repo DL-261/rgmfa-runs --hf-prefix molab/")
JOB = f"{TEST} --rehearse --runs P_seed42 && {TEST}"
AT_MASTER = ('git fetch -q origin && test "$(git rev-parse HEAD)" = "$(git rev-parse origin/master)" '
             '&& git log -1 --format="evaluation commit %h: %s"')
if not DATA_OK:
    print("not run: cell 4 failed")
elif sh(AT_MASTER, cwd=REPO) != 0:
    print("not run: the clone is not at origin/master. Run cell 2, check that it ends without an exit code, "
          "then run this cell again")
elif sh(f"{PY} -m pytest -q", cwd=REPO) == 0:
    sh(f"{PY} scripts/molab/job.py start --name test --dir {JOBS} -- bash -c {shlex.quote(JOB)}", cwd=REPO)
```

```python
# cell 6: look at the background job. Run it whenever you want to see how far it is.
INSTALLED  # makes marimo run cell 3 first
sh(f"{PY} scripts/molab/job.py status --name test --dir {JOBS} --lines 3", cwd=REPO)
sh(f"grep -h -E '^\\[|^Done|^Saved|^=== |FAILED|Error' {JOBS}/test.log | tail -60", cwd=REPO)
```

### How marimo runs these cells

- marimo re-runs cells on its own. Running cell 1 also runs every cell that uses `sh`, so cells 2 to 6 follow by
  themselves, and a notebook that restarts may run everything again. That is fine: every step is safe to repeat.
  `job.py start` starts nothing while the job runs, and `run_matrix.py` and `run_test.py` skip the runs already stored on
  Hugging Face.
- Running cell 2 (the pull) does not re-run cell 5. After a pull, run cell 5 yourself. Cell 5 starts nothing while
  the clone is not at origin/master, so a pull that failed or was forgotten cannot run old code.
- A name can be defined in only one cell. Do not copy `sh`, or any `import` line, into another cell.
- If `/tmp/RG-MFA` is gone when you come back, the session was reset. Run cell 1: it clones again and the rest follows.
- A run cut off by the end of a session is lost, because its folder in `/tmp` is gone. Running cell 5 in the new session
  trains it again from the start. Runs that finished before are skipped.

## Getting the results back

- Each finished run is in `DL-261/rgmfa-runs` under `molab/<run>/`: every file of the run folder except `last.pt`.
  On a laptop: `hf download DL-261/rgmfa-runs --include "molab/<run>/*" --exclude "*.pt" --local-dir <folder>`.
- The prefix keeps molab runs apart from the laptop runs already in the repo (`B1_seed42/`, `B2_seed42/`, ...). A run
  folder that exists in the repo is never written again.
- Download the notebook as a Jupyter notebook (`.ipynb`) when a task has ended: it keeps what the cells printed (the
  Markdown download does not). Name it `NN_what.ipynb` (the name is in the comment of cell 5) and keep it in
  `scripts/molab/runs/`, which is git-ignored. Or paste what cells 5 and 6 printed into the chat.

| File | Task |
| --- | --- |
| `01_seed42_lambda_b0_b1.ipynb` | first session: checks, test suite; seed 42: B2 with lambda 4, 1 and 12, then B0 and B1 (job name `seed42`) |
| `02_seed42_b2_a1_a2_p.ipynb` | meant as seed 42 with lambda = 1: B2, A1, A2 and P (job name `train`, from here on). Its git pull had failed, so A1, A2 and P trained at lambda = 4 (kept as `A1/A2/P_lam4_seed42`), and job 01's lambda = 4 B2 was stored again as `B2_seed42` (deleted) |
| `02b_seed42_b2_a1_a2_p.ipynb` | seed 42 with lambda = 1: B2, A1, A2 and P |
| `03_seeds_b2_a2_p_a0.ipynb` | seeds 123 and 2026: B2, A2 and P; seed 42: A0. The job stopped after storing three runs; this notebook is the rerun in a new session, which skipped them (same config) and trained the other four |
| `04_seeds_b1_a1_a0_b0.ipynb` | seeds 123 and 2026: B1, A1, A0 and B0, so that every model has three seeds |
| `05_test_21_runs.ipynb` | the final test evaluation of the 21 frozen runs (`scripts/run_test.py`, job name `test`) |

## When something fails

| Printed | Meaning | Fix |
| --- | --- | --- |
| token `starts with: (empty)` | molab does not pass the secret | add the secret named exactly `GITHUB_TOKEN`, then restart the notebook |
| `GitHub accepts the token: 401` | GitHub does not know this value | it was mistyped, expired or revoked (a password does not work): make a new token |
| `401` again, with the same fingerprint as before you changed the secret | the notebook still holds the old value | restart the notebook |
| `token can read the repo: 404` | the token has no access to RG-MFA | make it again with the settings in "Secrets" |
| `WARNING: ... torch ... changed` or `... differ from requirements-lock.txt` (cell 3) | the install changed what must not change | stop and send the output |
| `suite fingerprint ... differs` (cell 4) | this machine corrupts images differently from the laptops | stop: runs from it would not be comparable |
| `cannot write to DL-261/rgmfa-runs` | `HF_TOKEN` is missing or read-only | make a token with write access to the repo and restart |
| `--hf-repo needs a --runs-dir outside the repo` | cell 5 trains into the clone's `runs/`, which holds the laptop runs' committed files | copy cell 5 again from this README (it has `--runs-dir /tmp/rgmfa-runs`) |
| `[fail] <run>: train.py ended with exit code N; going on with the next run` (cell 6) | that run failed; the runs after it still train, and the job ends with exit code 1 | send the output of cell 6; the traceback is above the line in `storage/jobs/<job>.log` |
| `not run: the clone is not at origin/master` (cell 5) | cell 2 was not run after Claude's last push, or it failed | run cell 2; it must end without `[exit code N]`; then run cell 5 |
| `[fail] <run>: ... was trained with another config (...)` (cell 6) | a run of that name exists with other settings, e.g. trained before a config change; it is not skipped and not stored | send the output of cell 6: the stored run is renamed to a variant on Hugging Face, then run cell 5 again |
| `[fail] P_seed42: ... accuracy differs by up to ...` (cell 6, rehearsal) | this machine does not reproduce the validation result; the job stopped before the test split | send the output; do not start the test another way |
| `[fail] <run>: ... is not the file that the committed validation report was made from` (cell 6) | a stored file changed after the design freeze | send the output; that run is not scored until it is explained |
