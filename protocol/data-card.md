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
Computed from 857 development recordings that are not in the pilot set. They are pooled over classes and carry no label information.

- Duration (s): min 1.751, median 6.420, max 18.458
- Events per recording: min 40981, median 311442, max 1594557
- Events per second (median over recordings): 48379
- ON fraction (all events): 0.5164

Event rate over time (events per second, mean over recordings still running, 50 ms bins from the first event, up to the median duration):

62917 63782 63342 62104 61562 61882 61016 59978 59486 58849 59163 58194 57854 57989 58465 58818 57899 57840 58929 58769 58406 58448 58530 59452 59010 58555 57908 57780 57711 57035 55895 55939 56000 55626 55429 55667 56174 56418 56903 56427 56373 55761 55610 56065 55967 54887 55303 55755 55305 54598 53950 54306 54914 55163 54743 55620 55994 55889 55472 54671 54886 54616 54944 55535 54516 53728 53378 54205 54220 54169 54112 53545 53369 53943 53470 53645 53594 53410 53206 53308 53484 53834 52799 53135 54154 54017 53910 54461 54904 53989 53565 53627 53482 52999 52915 52405 51873 52168 52514 53260 54099 54984 55009 54605 55325 55483 55204 54777 55029 55407 55875 56051 55338 56068 55581 56598 56166 55536 55110 55154 55003 54809 55577 55834 57161 57587 56313 55691 56845

Occupancy, ON events, per 10,000 of all ON events; row y = 0..31 (top line y = 0), column x = 0..31 (4 x 4 pooled pixels):

```
   1    1    1    0    1    1    1    0    0    1    0    0    0    0    1    0    1    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
   2    0    1    1    1    1    1    1    1    0    1    1    0    0    0    0    0    0    1    0    0    0    0    0    1    1    0    0    0    0    0    0
   1    1    1    1    1    1    0    0    1    1    1    1    1    1    1    1    1    1    1    1    0    0    0    1    1    0    0    0    0    0    0    0
   1    1    0    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    0    0    0    0    0    0
   1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    0    1    1    1    0    0    0    0
   1    1    1    1    1    1    1    1    1    1    2    2    2    1    2    1    2    2    2    1    2    1    1    1    1    1    1    1    1    1    1    0
   1    1    1    1    1    1    1    2    2    3    3    2    2    3    2    2    2    2    2    2    2    2    2    2    1    1    1    1    1    1    0    0
   1    1    1    1    2    2    3    4    4    5    4    4    4    3    4    3    2    3    3    3    4    3    3    3    3    2    2    2    1    1    1    1
   1    1    1    2    3    5    6    6    6    6    6    6    5    5    5    4    4    3    4    5    5    5    5    5    4    4    3    2    1    1    1    1
   1    2    2    4    5    7    8   10   10   10    9    8    8    8    9    9   10    8    7    8    7    6    7    8    8    6    4    3    2    2    1    1
   1    2    3    4    6    9   13   12   15   14   13   12   11   12   11   12   13   14   11   10   10   10   11   11   11    9    7    5    3    2    1    1
   2    2    3    6    9   10   15   18   18   17   19   15   15   15   16   13   12   15   15   13   14   14   12   13   12   10    7    6    3    2    1    1
   2    3    5    6   10   13   16   19   18   20   18   18   17   19   19   18   17   21   17   16   14   15   14   13   11    9    7    6    4    2    2    1
   3    4    6    7   10   15   17   18   19   25   21   20   19   22   19   15   16   17   15   17   13   14   13   12   10    9    6    5    4    2    2    1
   3    6    6    8   10   15   17   18   19   21   21   17   19   21   20   22   17   19   16   16   15   13   14   12   11    9    8    6    3    3    2    2
   3    5    7    8   13   15   16   21   23   21   19   22   19   19   21   22   18   17   17   15   14   13   13   11   11   10    8    6    4    3    2    1
   4    5    6    8   12   16   16   20   22   21   21   19   22   19   22   18   18   18   19   14   15   14   13   12   12    9    8    6    4    3    2    2
   5    5    6    9   11   15   16   21   21   24   24   18   22   19   19   23   19   21   19   17   16   16   15   13   12   10    8    6    5    3    2    2
   3    5    7   10   12   16   19   22   22   25   22   24   22   23   23   23   24   22   19   19   19   19   16   15   15   11    8    6    4    3    2    2
   3    5    8   10   12   17   18   20   24   29   27   26   27   22   27   23   26   24   25   21   21   19   18   18   14   10    8    6    5    3    3    2
   5    5    8   10   12   15   20   21   27   33   33   31   30   28   28   31   30   28   26   28   23   23   20   17   12   11    9    6    5    3    3    2
   4    6    8   10   11   17   20   18   26   28   30   35   34   35   32   33   31   31   32   28   25   25   20   17   12    9    7    6    4    3    3    2
   4    4    6   10   12   15   17   20   28   32   37   34   39   36   40   32   29   34   31   29   24   24   20   15   11    8    7    6    4    3    2    1
   4    4    7   10   10   15   15   19   27   29   36   40   37   38   37   36   31   32   34   32   22   22   20   12   11    7    6    5    4    3    2    2
   4    4    7    9   10   12   12   14   22   28   37   41   39   39   38   36   33   30   28   27   23   18   15   11    8    6    5    5    4    2    2    2
   5    4    6    7   10   12   13   16   20   27   30   35   35   32   36   33   27   26   24   22   21   15   12   10    7    6    5    4    3    2    2    1
   5    5    6    6    9   11   10   17   15   23   33   32   28   33   31   28   26   23   20   20   20   14   13    8    7    5    5    3    2    2    1    1
   2    4    5    7    7    9    8   11   14   27   25   30   32   30   27   21   19   17   17   15   14   12   11    7    6    4    4    3    2    2    2    1
   2    2    4    5    5    8    7    9   11   16   21   25   25   25   23   22   16   15   16   12   12    9    8    5    4    5    3    3    2    1    1    1
   1    3    2    4    5    6    8    7   10   12   18   17   20   20   17   17   14   13   13   11    8    9    7    5    4    4    3    2    2    1    1    1
   1    2    2    3    4    4    5    6    9   13   14   14   14   15   14   15   13   13   10   12   11    8    7    5    5    3    2    2    1    1    1    1
   1    1    1    2    2    3    3    5    4    6    6   11   10    9   10   11    9    8    7    8    8    7    5    4    3    3    2    1    1    1    1    0
```

Occupancy, OFF events, per 10,000 of all OFF events; row y = 0..31 (top line y = 0), column x = 0..31 (4 x 4 pooled pixels):

```
   1    1    1    0    1    1    1    0    1    1    1    1    1    1    1    1    1    0    0    0    0    0    1    0    0    0    0    0    0    0    0    0
   1    0    1    1    1    1    1    1    1    1    1    1    1    0    0    1    1    0    1    1    0    0    1    0    1    1    1    0    0    0    0    0
   1    1    1    1    1    1    0    0    1    1    1    1    1    1    1    1    1    1    1    1    0    1    1    1    1    1    0    0    0    0    0    0
   1    1    0    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    0    0    0    0
   1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    1    0    1
   1    1    1    1    1    1    1    1    1    1    2    2    2    1    2    2    2    2    2    2    2    1    1    1    1    1    1    1    1    1    1    0
   1    1    1    1    1    1    1    2    2    2    3    2    3    3    2    2    3    2    3    3    2    2    2    2    2    1    1    1    1    1    1    1
   1    1    1    1    1    2    3    3    4    4    4    4    4    4    4    3    3    3    3    3    4    4    3    3    3    2    2    2    1    1    1    1
   1    1    1    2    3    5    5    6    6    6    6    6    6    6    5    5    4    4    5    5    5    5    5    5    4    4    3    2    2    1    1    1
   1    2    2    4    5    6    8    9   10    9   10    9    8    9    9    9   10    8    8    8    7    7    8    8    8    6    5    3    3    2    1    1
   1    2    3    4    6    8   12   12   14   13   13   12   12   12   11   12   13   13   12   11   11   11   12   12   12    9    7    5    4    2    1    1
   2    2    3    6    8   10   14   17   18   17   19   15   15   16   15   14   13   15   16   14   15   16   14   14   12   10    7    6    4    2    1    1
   2    3    4    6    9   11   15   17   19   20   19   17   18   19   20   18   18   22   19   17   15   16   16   14   11   10    8    6    4    2    2    1
   3    3    5    6    8   13   15   17   17   22   21   19   19   22   19   17   17   19   16   17   14   15   14   13   11   10    7    6    4    3    2    2
   2    4    5    7   10   14   15   16   18   20   22   17   18   20   20   23   19   19   17   17   16   14   15   12   11    9    8    6    4    3    2    2
   3    4    6    7   10   11   15   17   20   18   18   20   18   19   20   22   19   20   18   16   15   14   14   12   11   10    8    6    5    3    2    2
   3    5    5    8   10   14   14   18   18   19   21   20   21   20   22   18   20   19   19   16   18   15   14   13   13   10    8    7    5    3    2    2
   4    4    6    8   10   13   15   19   19   22   22   19   23   21   22   23   21   22   20   20   18   18   16   14   13   11    9    6    5    4    3    2
   3    4    6    9   11   14   17   19   21   24   23   25   23   24   24   26   26   22   22   21   20   20   17   16   15   11    9    7    5    4    3    2
   4    5    8    9   12   15   17   18   24   26   27   26   27   24   27   26   28   27   26   24   22   22   21   19   14   11    9    7    6    4    3    2
   4    5    8   10   11   13   19   21   25   31   33   32   30   31   31   33   32   31   29   31   25   25   20   18   12   12    9    7    5    4    3    3
   4    6    7   10   10   15   18   17   24   28   31   34   38   35   35   34   33   33   34   30   27   28   24   18   13   10    8    7    5    3    3    2
   4    4    6   10   12   14   15   18   27   31   35   34   38   38   38   33   33   36   32   31   27   26   22   18   12    9    7    7    5    3    3    2
   4    4    7   10    9   14   15   18   27   29   33   39   40   41   39   39   34   34   35   35   27   24   22   13   12    8    7    6    5    3    2    2
   4    4    6    9    9   12   12   13   21   27   34   38   41   40   41   35   35   32   30   30   26   21   17   12    9    7    6    5    5    3    3    2
   4    3    6    7    9   11   12   14   18   22   28   31   36   33   35   34   29   28   25   23   21   16   13   11    8    6    6    5    4    3    2    2
   4    4    5    6    8   10    9   14   13   20   28   27   28   28   28   26   24   22   21   20   19   14   13    8    7    5    5    3    2    2    2    1
   2    3    4    6    6    7    8    9   12   21   22   26   27   25   25   20   18   16   16   15   14   12   10    7    6    4    4    4    3    2    2    2
   2    2    3    4    5    6    7    8    9   12   16   20   20   21   21   18   16   14   15   13   11    9    8    6    5    5    3    3    2    1    2    1
   1    2    2    3    4    4    6    6    8    9   15   14   17   19   15   15   14   13   13   11    9    8    7    5    5    4    3    2    2    1    1    1
   1    1    2    2    3    3    4    5    7    9   11   12   13   14   12   13   12   11   10   10   10    7    7    5    4    3    3    2    1    1    1    1
   1    1    1    2    2    2    3    4    3    5    6    8    9    8    8   10    8    8    8    8    8    6    5    4    3    3    2    1    1    1    1    0
```
