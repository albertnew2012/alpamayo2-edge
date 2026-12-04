#!/usr/bin/env python
"""Ask Alpamayo 2 Edge a free-form question about your own image file(s).

    python demo/ask_image.py photo.jpg -p "Is an emergency vehicle approaching?"
    python demo/ask_image.py a.jpg b.jpg c.jpg -p "What changed between them?"

Same CLI shape as qwen35-lab/vlm.py (paths, -p, -n), so the two models can be
asked the identical image + question.

How the prompt is built
-----------------------
The repo's VQA path (helper.prepare_vqa_inputs) only accepts the dataset
profile: 6 cameras x 4 frames. A single photo can't satisfy that, so this
script builds the SAME message format by hand and then reuses the repo's own
tokenizer/normalisation (_tokenize_messages) and answer generator
(text_tasks.generate_vqa_answer):

    system:  the checkpoint's system prompt
    user:    "Front camera: " <t=-0.2s> [img] <t=-0.1s> [img] <t=0.0s> [img]
             "\n" <question>

Every image is labelled as the front camera; with several images they are
treated as consecutive frames 0.1 s apart, the last one at t=0.0s. Images are
resized to the VQA pixel budget (163,840-196,608 px). This is outside the
model's training profile (it saw 24 frames from 6 cameras), so answers on
single internet photos are a best effort, not a benchmark.
"""

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
DEFAULT_MODEL = REPO / ".work" / "Alpamayo2-Edge"

FRONT_CAMERA = 1  # chat_template.CAMERA_DISPLAY_NAMES[1] == "Front camera"
FRAME_STEP_US = 100_000


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="image file(s), oldest first")
    ap.add_argument("-p", "--prompt", default="Describe what you see in detail.")
    ap.add_argument("-n", "--max-new-tokens", type=int, default=512)
    ap.add_argument("--model-id", default=str(DEFAULT_MODEL))
    ap.add_argument("--attn-implementation", default="sdpa")
    ap.add_argument("--show-prompt", action="store_true", help="print the tokenized prompt text")
    args = ap.parse_args()

    for p in args.paths:
        if not p.exists():
            sys.exit(f"ask_image: no such file: {p}")

    import torch
    from torchvision.io import ImageReadMode, decode_image

    from alpamayo2_edge.chat_template import build_vqa_conversation
    from alpamayo2_edge.checkpoint import load_model
    from alpamayo2_edge.helper import _check_image_layout, _tokenize_messages, get_processor, to_device
    from alpamayo2_edge.sample import VQA_CAMERA_PIXEL_BOUNDS
    from alpamayo2_edge.text_tasks import generate_vqa_answer

    # ---- images -> the in-memory sample layout the repo's prompt builder reads
    frames = [decode_image(str(p), mode=ImageReadMode.RGB) for p in args.paths]  # [3, H, W] uint8
    n = len(frames)
    data = {
        # build_vqa_conversation only reads these keys; each frame is [1, 3, H, W]
        "image_frames": [f.unsqueeze(0) for f in frames],
        "camera_indices": torch.full((n,), FRONT_CAMERA, dtype=torch.int64),
        "absolute_timestamps": torch.arange(n, dtype=torch.int64) * FRAME_STEP_US,
        "camera_pixel_bounds": {FRONT_CAMERA: VQA_CAMERA_PIXEL_BOUNDS[FRONT_CAMERA]},
    }

    # ---- model
    t0 = time.time()
    model, _ = load_model(args.model_id, device="cuda", dtype="bfloat16",
                          attn_implementation=args.attn_implementation)
    model.eval()
    print(f"  loaded {Path(args.model_id).name} in {time.time() - t0:.1f}s", file=sys.stderr)

    # ---- prompt: same builder and tokenizer path as helper.prepare_vqa_inputs
    _check_image_layout(model.config)
    messages = build_vqa_conversation(
        data, args.prompt,
        include_camera_ids=model.config.include_camera_ids,
        system_prompt=getattr(model.config, "system_prompt", None),
    )
    processor = get_processor(model.tokenizer, model.config)
    tokenized = _tokenize_messages(messages, processor, include_closed_thinking=False)
    inputs = to_device({"tokenized_data": tokenized}, device="cuda")
    n_in = tokenized["input_ids"].shape[1]
    if args.show_prompt:
        import re
        text = model.tokenizer.decode(tokenized["input_ids"][0])
        text = re.sub(r"(?:<\|image_pad\|>)+", lambda m: f"[{m.group(0).count('<')} image tokens]", text)
        print(text, file=sys.stderr)
    print(f"  {n} image(s), {n_in:,} input tokens -> generating (max {args.max_new_tokens})\n",
          file=sys.stderr)

    # ---- generate (greedy, stops at text EOS or the trajectory boundary)
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        answer = generate_vqa_answer(model, inputs, max_new_tokens=args.max_new_tokens)
    print(answer)
    print(f"\n  answered in {time.time() - t0:.1f}s"
          f" | peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()
