"""Default configuration for GHOST perception (grounding + paint + augmentation).

Every knob lives in one nested-free dict so training and inference share it verbatim
(store the cfg next to a checkpoint and the policy paints exactly like the data factory).
"""
from __future__ import annotations

import copy
from typing import Any


def default_cfg() -> dict[str, Any]:
    return copy.deepcopy(_DEFAULT)


def merge_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    out = default_cfg()
    for k, v in (cfg or {}).items():
        out[k] = v
    return out


_DEFAULT: dict[str, Any] = {
    # ---- backend ---------------------------------------------------------------------------
    "backend": "sam3",                 # sam3 | gt | color
    "sam3_model": "ml-resources/sam3",  # HF id (ungated mirror of facebook/sam3) or a local dir (/weights/sam3)
    "sam3_local_files_only": True,
    "sam3_device": "auto",             # auto | mps | cuda | cpu
    "sam3_dtype": "auto",              # auto (fp16 on mps/cuda, fp32 on cpu) | float16 | bfloat16 | float32
    "sam3_threshold": 0.10,            # instance score (sigmoid(logit) * presence) the backend returns
    "text_min_score": 0.10,            # text route: best instance for the phrase must reach this
    "pool_min_score": 0.10,            # goal route / cross-view pool: "object" instances below are ignored
    "text_color_fallback": True,       # phrase prompt found nothing -> "object" instance of the phrase colour
    "robot_min_score": 0.30,           # robot prompts: instances below are ignored
    "sam3_mask_threshold": 0.5,
    "sam3_object_prompt": "object",
    "robot_prompts": ("robot", "gripper"),
    "min_instance_px": 30,
    "max_instance_frac": 0.30,         # drop instances covering more than this fraction (table, floor)
    "nms_iou": 0.7,

    # ---- routes / consensus ----------------------------------------------------------------
    "use_text_route": True,
    "use_goal_route": True,
    "goal_match_max_cost": 3.0,        # Hungarian cost above which a cur<->goal pair is not a match
    "goal_move_thr": 0.35,             # motion score above which an instance "moved"
    "goal_dest_overlap": 0.08,         # min fraction of the dilated ghost covered by a destination
    "consensus_iou": 0.5,
    "robot_overlap_drop": 0.5,         # instance dropped when this fraction of it is robot
    "cross_view_max_de": 40.0,         # max Lab distance for colour association across cameras

    # ---- synthesised ghost -----------------------------------------------------------------
    "lift_px_frac": 1.0,               # lift: raise by this many target heights (side views)
    "lift_scale_overhead": 1.15,       # lift seen from above: grow about the centroid
    "tip_angle_deg": 90.0,

    # ---- timing / propagation --------------------------------------------------------------
    "reground_every": 40,
    "search_every": 4,                 # target empty in every view after a full grounding: re-ground this often
    "search_backoff_max": 3,           # search gaps double each miss, up to search_every * 2**3 = 32 steps
    "gt_full_every_step": True,        # gt backend: exact masks every step (identity tracked), no propagation
    "gt_goal_color_fallback": False,   # gt backend without goal-image masks: skip the goal route
    "gripper_close_delta": 0.05,       # closed when opening fell this far below the last open level
    "gripper_settle": 0.01,            # |delta gripper| below this between calls = settled
    "gripper_event_timeout": 8,        # fire the event this many steps after a flip even if not settled
    "grasp_touch_px": 15,              # target within this of the robot at a close event = grasped
    "prop_scale": 0.5,                 # change detection resolution (masks are returned at native res)
    "prop_change_thr": 40.0,           # sum |RGB| difference vs background model = changed pixel
    "prop_follow_max_rms": 30.0,       # template-match RMS (grey levels) above which the follow falls back
    "prop_blur": 5,
    "prop_motion_px": 40,              # robot may move this far between calls (+ per step below)
    "prop_motion_px_per_step": 12,
    "prop_local_radius": 60,           # gripper-local window for the target-follow centroid
    "prop_shadow_suppress": True,
    "prop_min_component_px": 40,
    "memo_size": 8,

    # ---- paint -----------------------------------------------------------------------------
    "bg_brightness": 0.15,
    "bg_desaturate": 0.70,
    "outline_px": 2,
    "target_color": (0, 255, 255),     # cyan (RGB)
    "destination_color": (255, 255, 0),  # yellow
    "ghost_color": (255, 0, 255),      # magenta
    "ghost_alpha": 0.5,
    "paint_passthrough": ("wrist",),   # cameras returned raw
    "paint_wrist": False,              # also ground + paint the wrist view (target, destination, gripper; no
                                       # ghost: the goal can't be rendered from where the wrist is now)

    # ---- augmentation (training only; calibration json overrides these if present) ---------
    "aug_morph_px": 3,                 # erode/dilate uniformly in [-3, 3] px
    "aug_drop_p": 0.05,                # whole-mask drop probability per mask per step
    "aug_drop_p_max": 0.10,            # cap on calibrated drop_p: the 320 px bench's empty masks are mostly
                                       # tiny objects SAM 3 can't see at that size, not normal mask noise
    "aug_shift_px": 4,                 # +-4 px translation
    "aug_keys": ("target", "destination", "ghost", "robot"),
}
