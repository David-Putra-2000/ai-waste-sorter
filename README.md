# AI Waste Sorter

You show an item to a camera. An AI decides if it is plastic, paper or food waste. Then only the right bin opens its lid.

Made by Team Bin Brains (Class 6) for the Bharat AI Challenge 2026.

**Try the page:** https://ai-waste-sorter-nine.vercel.app (Chrome; the AI works without the bins)

## Demo video

https://github.com/user-attachments/assets/2a441293-2c20-489f-a6f9-e2d8dcbdcdb9

## How it works

1. The laptop camera sees the item.
2. The AI on the web page gives a score for plastic, paper, food and nothing.
3. If one score averages 85% or more over one second, the page sends `1`, `2` or `3` over Bluetooth.
4. The Arduino opens that lid for 3 seconds, then shuts it.
5. If the AI is not sure, the page asks "What's this?" and a person picks.
6. A distance sensor at the top of each bin shows how full it is. The page warns at 70%.

The camera picture is checked on the laptop. It is not saved or sent anywhere.

## Parts

Arduino Uno R3 (compatible board), 3 SG90 servo motors, 3 HC-SR04 ultrasonic sensors, HM-10 Bluetooth module, 1k and 2.2k resistors, capacitors, breadboard, jumper wires, USB power for the motors, cardboard bins, and a laptop with a camera.

## Wiring

| Bin | Servo signal (through a 1k resistor) | Sensor Trig | Sensor Echo |
|---|---|---|---|
| 1 Plastic (dark blue) | 9 | 4 | 5 |
| 2 Paper (light blue) | 10 | 6 | 7 |
| 3 Food (green) | 11 | 8 | 12 |

- HM-10 TXD goes to pin 2.
- Pin 3 goes to HM-10 RXD through a 1k resistor, with a 2.2k resistor from RXD to GND. This lowers 5V to about 3.4V, which is safe for the module.
- The sensors and the HM-10 get 5V and GND from the Arduino.
- The servos have their own 5V supply, with capacitors across it. **All the GND wires are joined.**

## Run it

1. Open `arduino/waste_sorter/waste_sorter.ino` in the Arduino IDE and upload it to the Uno.
2. Test the lids: type `1`, `2` or `3` in the Serial Monitor (9600 baud).
3. Open the page in Chrome, allow the camera and connect Bluetooth. To run your own copy: `cd web && python3 -m http.server`, then open http://localhost:8000.

Every servo sits a bit differently, so you may need to change `OPEN_ANGLE` and `CLOSED_ANGLE` in the sketch.

## The AI

| | First AI | Current AI |
|---|---|---|
| Training pictures | 1,120 | 12,010 |
| Right on the same 1,998 new pictures | 67% | 97% |

These were photos. Expect more mistakes with a real camera, mostly with paper.

- `kaggle/train.py`: trains the first AI. Its own test results are in `model-old/report.txt`.
- `kaggle/prep_v2.py`, `kaggle/train_v2.py`: clean the pictures and train the current AI (EfficientNetV2-S). Results are in `training-v2/`.
- `web/model/`: the current AI, used by `web/index.html`.

## Help and dates

An adult and an AI assistant (Claude) helped with the Arduino code, the web page and training the AI.

The project was planned in November 2026 and built in December 2026. It was added to GitHub on 25 December 2026, one part at a time, so the commit dates show the upload and not the building.

## Dataset credit (current AI)

Licences are as listed on Kaggle. They were not checked at the original sources. Some sets (faces, hands, textures) come from research groups and may be for research or academic use only, so check them before any commercial use.

- Waste: `alistairking/recyclable-and-household-waste-classification` (MIT), `sumn2u/garbage-classification-v2` (MIT), `mostafaabla/garbage-classification` (ODbL), `techsash/waste-classification-data` (CC BY-SA 4.0), `meetnagadia/collection-of-different-category-of-leaf-images` (ODbL), `kunals99/bdwaste-digestible-and-indiges-waste-in-bangladesh` (Apache 2.0)
- "Nothing": `awsaf49/coco-2017-dataset` (CC BY-SA 4.0), `itsahmad/indoor-scenes-cvpr-2019` (DbCL), `jessicali9530/lfw-dataset` (other), `shyambhu/hands-and-palm-images-dataset` (DbCL), `atamansemerci/describable-textures-dataset-dtd` (MIT; DTD by Cimpoi et al., Oxford VGG)
