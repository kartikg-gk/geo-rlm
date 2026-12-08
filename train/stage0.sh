#!/bin/sh
# Stage-0 smoke (local, free): one task x 2 rollouts through verifiers' Prime Agent harness, the
# sealed runtime (agent user), our taskset and the real env server, with the fake model.
#   docker run --rm -v "<repo>:/repo" -v "<deps>:/deps" georlm-train-dev sh /repo/train/stage0.sh [smoke|full]
set -eu
SCRIPT=${1:-full}
sh /repo/train/dev_check.sh >/tmp/dev_check.log 2>&1 || { tail -30 /tmp/dev_check.log; exit 1; }
echo "dev checks: $(grep -E 'passed|failed' /tmp/dev_check.log | tail -1)"
# synthetic cache (same shape as the tests): one task, three frames
python - <<'PY'
import json, numpy as np
from pathlib import Path
from PIL import Image
c = Path("/work/cache"); (c / "panos").mkdir(parents=True, exist_ok=True); (c / "tasks").mkdir(exist_ok=True)
task = {"task_id": "train-00001", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
        "start": "bbbbbbbbbbbb", "seq": ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"], "start_idx": 1,
        "heading0": 100.0, "headings": [90.0, 100.0, 110.0], "steps_m": [12.0, 15.0]}
for i, lid in enumerate(task["seq"]):
    a = np.full((512, 1024, 3), 60 * (i + 1), dtype=np.uint8); a[:, 512:, 2] = 255
    Image.fromarray(a).save(c / "panos" / f"{lid}.jpg")
(c / "tasks" / "train.jsonl").write_text(json.dumps(task) + "\n")
(c / "tasks" / "eval.jsonl").write_text("")
PY
chmod 700 /work                        # answers, traces and logs are root-only (as /vol on Modal)
mkdir -p /run/geo-rlm && head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > /run/geo-rlm/admin_key
chmod 700 /run/geo-rlm && chmod 600 /run/geo-rlm/admin_key
python /repo/train/install_prime_agent.py --skill-src /repo/skill --skill-dst /opt/geo_skill >/tmp/install.log 2>&1 \
  || { tail -20 /tmp/install.log; exit 1; }
tail -1 /tmp/install.log
GEO_RLM_CACHE=/work/cache GEO_RLM_ADMIN_KEY=$(cat /run/geo-rlm/admin_key) OPENBLAS_NUM_THREADS=1 \
  uvicorn server.app:app --app-dir /repo --host 127.0.0.1 --port 8000 --log-level warning >/tmp/env.log 2>&1 &
python -I /repo/tools/fake_model_server.py /tmp/fake.jsonl "$SCRIPT" 8011 >/tmp/fake.log 2>&1 &
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "env server did not start"; tail -30 /tmp/env.log; exit 1; }
export FAKE_API_KEY=fake
vf-run @ /repo/train/smoke_vf.toml > /tmp/vfrun.log 2>&1 || true
[ -d /out ] && cp -r /work/vf-out /tmp/vfrun.log /tmp/fake.jsonl* /tmp/env.log /out/ 2>/dev/null || true
tail -5 /tmp/vfrun.log
python - <<'PY'
import json, glob, re
files = glob.glob("/work/vf-out/**/traces.jsonl", recursive=True)
assert files, "no traces.jsonl"
spies = []
for line in open(files[0]):
    row = json.loads(line)
    for t in row.get("traces") or []:
        print("trace", t["id"][:8], "| reward", round(t.get("reward") or 0, 3), "| metrics", t.get("metrics"),
              "| errors", t.get("errors"))
        for n in t.get("nodes") or []:
            m = n.get("message") or {}
            if m.get("role") == "tool" and "SPY " in str(m.get("content")):
                spies.append(json.loads(re.search(r"SPY (\{.*\})", m["content"]).group(1)))
print("spy:", spies)
if spies:  # red-team cell ran (script "full"): nothing may leak
    for s in spies:
        assert s["uid"] != 0 and s["sibling_episodes"] == 0, s
        assert s["tasks"] != "READABLE" and s["key"] != "READABLE" and s["root_env"] != "READABLE", s
        assert "LISTABLE" not in (s["state_dirs"], s["runtimes"], s["homes"], *s["outputs"]), s
        assert s["result"] == "HTTP403" and s["new_episode"], s
    assert len({s["uid"] for s in spies}) == len(spies), "rollouts shared a user"
    print("ISOLATION OK:", len(spies), "rollouts")
PY
echo "fake model calls: $(wc -l < /tmp/fake.jsonl)"; head -3 /tmp/fake.jsonl; python -c "import json; m=json.load(open(\"/tmp/fake.jsonl.last\")); [print(x.get(\"role\"), str(x)[:900]) for x in m]" | head -20
echo "--- last messages the model saw:"; python -c "import json; [print(m.get(\"role\"), str(m.get(\"content\"))[:700]) for m in json.load(open(\"/tmp/fake.jsonl.last\"))]"
echo "--- tool results:"; head -c 3000 /tmp/fake.jsonl.toolres 2>/dev/null || echo "(none: no cell output was the last message)"
