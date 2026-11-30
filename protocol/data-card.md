# Data card: DVS Gesture

## Summary

DVS Gesture (IBM) records people performing 11 hand and arm gestures in front of an event camera. An event camera
does not take frames. Each pixel reports an event when the log brightness at that pixel changes by more than a
threshold: ON when it gets brighter, OFF when it gets darker. A moving arm therefore produces events along its
edges, and a still scene produces almost none. The dataset has 29 subjects. The README says the recordings were
made under 3 illumination conditions; the file names use 5 labels: fluorescent, fluorescent_led, lab, led, natural.
Several classes come in mirror pairs (right arm / left arm) and direction pairs (clockwise / counter clockwise), so
both where the motion happens and the order in which places are visited matter.

## Sensor and events

- Sensor: 128 x 128 pixels. x is the column (0..127), y is the row (0..127).
- An event is (x, y, polarity, time). Polarity 1 = ON, 0 = OFF. Times have microsecond resolution.
- One recording holds one gesture by one subject under one lighting condition, a few seconds long.

## Classes

| label | README name | description |
|---|---|---|
| 0 | hand clapping | both hands clap in front of the body |
| 1 | right hand wave | the right hand waves side to side |
| 2 | left hand wave | the left hand waves side to side |
| 3 | right arm clockwise | the right arm turns in a circle, clockwise |
| 4 | right arm counter clockwise | the right arm turns in a circle, counter clockwise |
| 5 | left arm clockwise | the left arm turns in a circle, clockwise |
| 6 | left arm counter clockwise | the left arm turns in a circle, counter clockwise |
| 7 | arm roll | the forearms roll around each other, forward or backward |
| 8 | air drums | the subject mimes playing drums |
| 9 | air guitar | the subject mimes playing a guitar |
| 10 | other gestures | random gestures that belong to none of the classes above |

Two things are unknown: whether sensor x grows toward the subject's left or right, and whether "right" and
"clockwise" are meant from the subject's view or the camera's view.

## Pilot data and scoring

The pilot uses 220 development recordings, 20 per class. Every candidate network is run on all 220 and scored by
recording accuracy: the predicted class of a recording is the argmax of your readout, `w_out` times the features
plus the bias, summed over the recording's views. Your readout W_out decides the class; nothing is fitted.

## Input encoding

- Default: 4 x 4 pooling, so 32 x 32 pooled pixels and 2,048 channels; channel = polarity * 1024 + y * 32 + x,
  with x and y the pooled coordinates. 2 x 2 pooling is allowed: 64 x 64 pooled pixels and 8,192 channels;
  channel = polarity * 4096 + y * 64 + x.
- Events are binned at the simulation step dt (default 1 ms). The input at step k counts the events of each channel
  with time t in ((k - 1) dt, k dt] after the view start; an event exactly at the view start arrives at step 0.
- Views: the default is 4 views of 2,000 ms each. View starts are spread evenly from the start of the recording to
  (recording length - view length); a single view is centred. A view past the end of a short recording receives
  no events.

## Statistics (L1)

Not yet computed.
