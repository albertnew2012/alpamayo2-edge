"""Session 11 (doc 16): what fine-tuning only the action expert does, and does not, change.

    python study/scripts/22_expert_only_finetune_check.py [--checkpoint study/outputs/closed_loop/grpo/final.pt]

Uses the expert that closed-loop GRPO trained (doc 13): only the 198.8 M flow-matching expert
parameters changed, the VLM (vision encoder, projector, language model) stayed frozen. Runs the
released model and the same model with the trained expert swapped in, on the README sample and
5 held-out samples, same seed, 6 candidates each, and compares:
  * the VLM's weights (must be identical)
  * the reasoning text and its token ids (step 1 of a planning call: VLM only)
  * the trajectories (step 2: the expert reading the VLM's KV cache)
Needs 19_intrinsics_sweep.py (for the held-out samples) and the GRPO checkpoint.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    OUT,
    REPO,
    banner,
    example,
    load_edge,
    load_sample,
    predict,
    prepare,
)
from closed_loop.edge_rl_policy import EdgeRLPolicy  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=str(REPO / "study/outputs/closed_loop/grpo/final.pt"))
parser.add_argument("--candidates", type=int, default=6)
args = parser.parse_args()

model, _ = load_edge()
import alpamayo2_edge.helper as helper  # noqa: E402

processor = helper.get_processor(model.tokenizer, model.config)
helper.get_processor = lambda tokenizer, config: processor

records = json.loads((OUT / "intrinsics" / "sweep.json").read_text())["records"][:5]
samples = [example()] + [{"clip_id": r["clip_id"], "t0_us": r["t0_us"], "nav_text": r["nav"]} for r in records]
inputs = [prepare(model, load_sample(**s)) for s in samples]


def run_all():
    out = []
    for inp in inputs:
        xyz, _, extra = predict(model, inp, num_traj_sets=args.candidates, seed=43)
        out.append((xyz[0].reshape(args.candidates, 64, 3).float().cpu().numpy(),
                    [str(c) for c in extra["cot"].reshape(-1)], extra["generated_ids"].cpu()))
    return out


banner("1. Parameter counts")
total = sum(p.numel() for p in model.parameters())
expert = sum(p.numel() for n, p in model.named_parameters() if n.startswith("expert."))
print(f"  whole model {total / 1e9:.2f} B; expert {expert / 1e6:.1f} M ({100 * expert / total:.1f} %); "
      f"VLM and the rest {(total - expert) / 1e9:.2f} B")

before = run_all()
vlm_before = {n: p.detach().clone() for n, p in model.named_parameters() if not n.startswith("expert.")}
policy = EdgeRLPolicy(model)  # marks only expert.* trainable
policy.load(Path(args.checkpoint), with_optimizer=False)
policy.mode = "eval"
changed = sum(float((p.detach().float().cpu() - q.float()).abs().max()) > 0
              for (n, p), q in zip(((n, p) for n, p in model.named_parameters() if n.startswith("expert.")),
                                   policy.initial, strict=True))
vlm_diff = max(float((p.detach() - vlm_before[n]).abs().max()) for n, p in model.named_parameters()
               if not n.startswith("expert."))
after = run_all()

banner("2. What changed after swapping in the GRPO-trained expert")
drift = np.sqrt(sum(float((m - i).pow(2).sum()) for m, i in zip(policy.master, policy.initial, strict=True)))
norm = np.sqrt(sum(float(i.pow(2).sum()) for i in policy.initial))
print(f"  expert tensors changed: {changed} of {len(policy.params)}; ||dW|| / ||W|| = {100 * drift / norm:.2f} %")
print(f"  VLM weights: max |difference| = {vlm_diff}")
same_text = same_ids = n = 0
shifts = []
for (xa, ca, ia), (xb, cb, ib), s in zip(before, after, samples, strict=True):
    n += len(ca)
    same_text += sum(a == b for a, b in zip(ca, cb, strict=True))
    same_ids += int(torch.equal(ia, ib)) * len(ca)
    shift = float(np.linalg.norm(xa[..., :2] - xb[..., :2], axis=-1).mean())
    shifts.append(shift)
    print(f"  {s['clip_id'][:8]} t0={s['t0_us'] / 1e6:4.1f}s: reasoning identical {sum(a == b for a, b in zip(ca, cb, strict=True))}/"
          f"{len(ca)}, plan moved {shift:.2f} m on average | {ca[0][:70]}")
print(f"  overall: reasoning text identical for {same_text}/{n} candidates, token ids identical for {same_ids}/{n}; "
      f"plans moved {np.mean(shifts):.2f} m on average")
