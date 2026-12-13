"""Check halo/environments/tasks/design/animation.py against GSAP itself: build one paused timeline per ease in Node,
seek it to many times, and compare every sampled value with value_at. Needs Node and gsap installed where Node can
resolve it (npm install gsap@3.15.1 in GSAP_DIR).

    GSAP_DIR=/tmp/gsapcheck python competition/check_animation_gsap.py
"""

import json
import os
import subprocess
import sys

from halo.environments.tasks.design.animation import EASES, value_at

TIMES = [round(0.013 * k, 3) for k in range(0, 200)]  # 0 to 2.587 s, off the tween boundaries and on them
NODE = """
const {gsap} = require("gsap");
const [tweens, times] = JSON.parse(process.argv[1]);
const out = tweens.map((tw) => {
  const target = {v: -999};
  const tl = gsap.timeline({paused: true});
  tl.fromTo(target, {v: tw.from}, {v: tw.to, duration: tw.duration, ease: tw.ease}, tw.delay);
  return times.map((t) => { tl.seek(t); return target.v; });
});
console.log(JSON.stringify({version: gsap.version, out}));
"""


def main():
    # Canonical tweens, one per ease: more than parse_spec's 16-tween cap, which bounds replies, not this check.
    tweens = [
        {"id": "e", "property": "x", "from": -80.0, "to": 120.0, "duration": 1.7, "delay": 0.4, "ease": ease}
        for ease in sorted(EASES)
    ]
    run = subprocess.run(
        ["node", "-e", NODE, json.dumps([tweens, TIMES])],
        capture_output=True,
        text=True,
        cwd=os.environ.get("GSAP_DIR", "."),
        check=True,
    )
    result = json.loads(run.stdout)
    worst = {}
    for tw, sampled in zip(tweens, result["out"], strict=True):
        worst[tw["ease"]] = max(abs(value_at(tw, t) - v) for t, v in zip(TIMES, sampled, strict=True))
    print(f"gsap {result['version']}, {len(tweens)} eases x {len(TIMES)} times")  # noqa: T201
    for ease, err in sorted(worst.items(), key=lambda kv: -kv[1]):
        print(f"  {ease:14s} max |python - gsap| = {err:.2e}")  # noqa: T201
    bad = {e: err for e, err in worst.items() if err > 1e-6}
    if bad:
        sys.exit(f"mismatch: {bad}")


if __name__ == "__main__":
    main()
