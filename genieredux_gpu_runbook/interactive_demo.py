"""
Minimal real-time interactive keyboard demo for GenieRedux-G on GPU.

Requires a local display (X11/Wayland desktop on the GPU laptop itself -- this
is NOT set up to run headless or over SSH/remote GUI). Install pygame first:

    pip install pygame

Run from inside the cloned GenieRedux repo root (same placement as
benchmark_gpu.py):

    python interactive_demo.py --tokenizer-ckpt checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
                                --guided-ckpt   checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
                                --inference-steps 25

Controls (verified against the real openai/coinrun action table in
coinrun/coinrun.cpp DISCRETE_ACTIONS, action_dim=7):
    RIGHT arrow      -> action 1 (RIGHT)
    LEFT arrow       -> action 2 (LEFT)
    UP arrow / SPACE -> action 3 (JUMP)
    RIGHT + UP       -> action 4 (RIGHT+JUMP)
    LEFT + UP        -> action 5 (LEFT+JUMP)
    DOWN arrow       -> action 6 (DOWN, e.g. off a crate)
    (nothing held)   -> action 0 (no-op)
    ESC / close window -> quit

This does NOT reuse generate_interactive_video() from models/genie_redux.py:
that function only decodes pixels once, after the ENTIRE rollout finishes
(see the `video = self.decode_from_codebook_indices(video_tokens)` call at
the very end of its loop) -- unusable for a live per-frame display. Instead,
like benchmark_gpu.py, this calls GenieReduxGuided.sample() once per frame
over a bounded sliding context window, which decodes-to-pixels every step.
"""

import time
import argparse
from collections import deque

import torch
import numpy as np
import pygame

from genie_runtime import (
    CONTEXT_FRAMES,
    build_model,
    configure_quality_preserving_cuda,
)

DISPLAY_SCALE = 8  # 64x64 -> 512x512 window, nearest-neighbor upscaled


def action_from_keys(keys):
    left = keys[pygame.K_LEFT]
    right = keys[pygame.K_RIGHT]
    up = keys[pygame.K_UP] or keys[pygame.K_SPACE]
    down = keys[pygame.K_DOWN]

    if right and up:
        return 4
    if left and up:
        return 5
    if right:
        return 1
    if left:
        return 2
    if up:
        return 3
    if down:
        return 6
    return 0


def frame_to_surface(frame_chw: torch.Tensor) -> pygame.Surface:
    # frame_chw: (3,64,64) float in [0,1]
    arr = (frame_chw.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr)
    surf = pygame.surfarray.make_surface(arr.swapaxes(0, 1))
    return surf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-ckpt", type=str, required=True)
    parser.add_argument("--guided-ckpt", type=str, required=True)
    parser.add_argument("--inference-steps", type=int, default=25)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: no CUDA GPU visible to PyTorch.")
        sys.exit(1)

    device = torch.device("cuda")
    configure_quality_preserving_cuda()
    print(f"Loading model on {torch.cuda.get_device_name(device)} ...")
    model = build_model(args.tokenizer_ckpt, args.guided_ckpt, args.inference_steps, device)
    print("Model loaded. Opening window...")

    pygame.init()
    win_size = 64 * DISPLAY_SCALE
    screen = pygame.display.set_mode((win_size, win_size))
    pygame.display.set_caption("GenieRedux-G interactive demo (CoinRun)")
    font = pygame.font.SysFont(None, 28)
    clock = pygame.time.Clock()

    frames = deque(maxlen=CONTEXT_FRAMES)
    actions_hist = deque(maxlen=CONTEXT_FRAMES)
    torch.manual_seed(0)
    for _ in range(CONTEXT_FRAMES):
        frames.append(torch.rand(3, 64, 64, device=device))
        actions_hist.append(0)

    running = True
    last_fps_values = deque(maxlen=30)

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        keys = pygame.key.get_pressed()
        action_id = action_from_keys(keys)
        actions_hist.append(action_id)

        prime_frames = torch.stack(list(frames), dim=1).unsqueeze(0)
        actions_tensor = torch.tensor([list(actions_hist)], dtype=torch.long, device=device)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            new_frame = model.sample(
                prime_frames=prime_frames,
                actions=actions_tensor,
                num_frames=1,
                mask_schedule="cosine",
                sample_temperature=1.0,
            )
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        frame_pixels = new_frame[0, :, 0].clamp(0, 1).detach()
        frames.append(frame_pixels)

        frame_ms = (t1 - t0) * 1000.0
        last_fps_values.append(1000.0 / frame_ms if frame_ms > 0 else 0.0)
        avg_fps = sum(last_fps_values) / len(last_fps_values)

        surf = frame_to_surface(frame_pixels)
        surf = pygame.transform.scale(surf, (win_size, win_size))
        screen.blit(surf, (0, 0))

        hud = f"action={action_id}  frame={frame_ms:6.1f} ms  avg_fps={avg_fps:5.2f}"
        text_surf = font.render(hud, True, (255, 0, 0))
        screen.blit(text_surf, (5, 5))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
