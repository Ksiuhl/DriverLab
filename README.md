# DriverLab

**Can a racing agent stay on course when its minimap disappears?**

DriverLab uses Python, OpenCV and NumPy to steer a simulated car. The controller reads a forward view, a rotating minimap and a speed measurement. Its steering, throttle and brake commands change the car's pose, which determines the next frame.

![Speed drops from 114 to about 84 km/h and recovers after a 1.4 second minimap interruption. Steering remains active.](docs/drive.svg)

In this run the map disappears at **3.8 s**. After 0.2 s without a reliable map, the controller caps its target at 76 km/h and continues steering from the visible road. At **5.2 s** the map returns. The car bottoms out around 84 km/h and accelerates again.

## Run the experiment

Use Python 3.12 in a virtual environment. Everything runs locally on the CPU. No game, capture device, trained weights or GPU required.

```bash
git clone https://github.com/Ksiuhl/DriverLab.git
cd DriverLab
python -m pip install -r requirements.txt
python -m driverlab.demo --chart run.svg --csv run.csv
python -m driverlab.demo --clear --chart clear.svg
python -m unittest discover -v
```

Open the SVG files in a browser to compare the two drives. Try `--offset 1.5` to start 1.5 metres to the right of the centerline. Positive steering turns right.

## What changed when the map went dark?

The same synthetic road, starting position and controller were used for both runs. Each run samples 11 simulated seconds at 30 Hz, starting at 108 km/h.

| Experiment | Frames without map | Forward progress¹ | Mean absolute offset | Peak absolute offset |
| --- | ---: | ---: | ---: | ---: |
| Map visible throughout | 0 | 336.4 m | 0.95 m | 2.46 m |
| Map hidden for 1.4 s | 42 | 319.2 m | 0.94 m | 2.71 m |

¹ Forward progress is the last sampled longitudinal position. Offset is the horizontal distance from the road center at that position. The car covers different ground over the same time interval, so the small difference in mean error is inconclusive. The larger peak error warrants testing on tighter bends.

## How the control loop works

| Module | Decision it supports |
| --- | --- |
| [Road detector](driverlab/road.py) | Which way does the road lead? Score candidate centers and widths in horizontal strips using pavement color, texture, road edges and paint. |
| [Minimap tracker](driverlab/minimap.py) | Which bend is coming next? Trace the route from the marker and use the previous direction to disambiguate tight switchbacks. |
| [Optical flow](driverlab/motion.py) | How quickly is the view turning? Track image features across frames and discount inconsistent motion. |
| [Controller](driverlab/pilot.py) | How much steering and pedal input should be applied? Combine confidence-weighted observations, smooth the steering request and choose a target speed. |
| [Simulator](driverlab/demo.py) | What does the next frame look like? Apply each command to a planar vehicle model and redraw the road and map from the new pose. |

The controller is rule-based. One important design choice is to distinguish **the current bend from the next one**. In a switchback the map can show a left turn ahead while the car is still turning right. The far bend informs speed planning, while local cues guide steering. If both visual cues stay unreliable for more than 140 ms, the controller releases the controls.

## Scope and limits

This repository contains the portable perception and control code from a racing game experiment, plus a synthetic test environment. The public demo supplies speed directly and reads road and map geometry from rendered pixels. Game-specific capture, HUD templates, live input adapters and private recordings are excluded.

The sensors assume a fixed 960 × 540 image layout. The simulation omits traffic, tire slip and collisions. These measurements describe one synthetic course. They do not establish generalization to unfamiliar games or real-world driving.

[Regression tests](tests) cover steering reversals, ambiguous map branches, missing observations, optical flow and closed-loop recovery.
