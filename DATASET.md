# FailureSpot LIBERO-10 data

The dataset contains 1,500 trajectories from π₀, π₀-FAST, and OpenVLA. Each policy has 50 episodes on each of 10 tasks. All trajectories were individually reviewed on video to annotate deviations and recoveries or confirm normal execution throughout.

## Episodes

Each policy directory contains files named `task{task_id}--ep{episode_id}.npz`. The three directories are `pi0/`, `pi0_fast/`, and `openvla/`. Task IDs range from 0 to 9 and episode IDs from 0 to 49.

| Field | Contents |
| --- | --- |
| `features` | Policy representations, shape `[T,D]`. |
| `action_chunks` | Predicted actions, shape `[T,H,7]`. |
| `timestamp_labels` | One binary failure label per policy timestamp, shape `[T]`. |
| `success` | Final trajectory outcome, 1 for success and 0 for failure. |
| `task_id`, `episode_id` | Task and episode identifiers within each policy. |

For π₀, π₀-FAST, and OpenVLA respectively, feature dimensions `D` are 1024, 2048, and 4096. Action horizons `H` are 50, 10, and 1.

## Timestamp annotations

Label 1 starts at the first clear deviation from the task objective, such as a missed grasp, a dropped object, or getting stuck while reaching. For a successful trajectory with a recorded recovery, the recovery timestamp and subsequent timestamps have label 0. When a deviation has no recorded recovery, label 1 continues to the end. Normal trajectories have label 0 throughout. A successful trajectory can contain an interval labeled 1.

The `timestamp_labels` arrays are already aligned to policy timestamps. The files under `annotations/` contain the boundary records in environment steps.
