# Activity classification

The classifier uses three internal states:

- ACTIVE: at least one worker or relevant machine has measured movement across tracked video observations, after the configured minimum observation window.
- INACTIVE: enough video frames cover enough time and no supported worker/machinery class was detected.
- UNKNOWN: a still image, too little video, a stationary object without confirmed activity, or other insufficient evidence.

A single still image is always UNKNOWN because motion cannot be inferred from one frame. A stationary worker does not automatically mean INACTIVE. A camera obstruction is not automatically INACTIVE; image-quality/occlusion checks should be added before production use.

Movement is measured in pixels per second. It depends on camera position, resolution, and perspective. It is not a physical speed in metres per second.

The initial threshold is a configurable heuristic, not a scientifically validated universal threshold. Evaluate it on annotated footage from the actual sites before operational use.
