# Test on an Android phone

`scripts/09_export_android.py` fills `work/phone_test` with everything except Google's test program.

## What you need

- A phone with 64-bit Android 8 or newer. Nothing is installed on it.
- A computer with Python 3 and `pip install numpy pillow opencv-python`.
- Google's [SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools) (they hold `adb`). Unpack the
  folder `platform-tools` beside `phone_test.py`.
- Google's ready-made TensorFlow Lite program `benchmark_model` for Android arm64, from the section "Native command-line
  binaries" of the [TensorFlow Lite documentation](https://ai.google.dev/edge/litert/models/measurement). Save it beside
  `phone_test.py` with the name `benchmark_model`. The study used the file dated 7 February 2025 with the SHA-256 checksum
  `5d45116eb86e3a23ea03318e93bfc8efb4dd0149d4692c127e7b0343faba1374`.

## Steps

1. On the phone, tap the build number seven times (Settings, About phone). Then switch on USB debugging in the developer options.
2. Connect the cable, accept the question on the phone, and run `python phone_test.py check`. Go on only if the phone and
   the computer agree.
3. Switch on airplane mode, switch off power saving, charge above 50%, close other apps, and keep the screen on.
4. `python phone_test.py speed` measures time and peak memory: 15 tests with 20 warm-up runs and 100 timed runs each.
5. `python phone_test.py steady` runs LiteCariesNet, YOLO11n and YOLOv8s for five minutes each, with three minutes of rest.
6. `python phone_test.py accuracy` runs LiteCariesNet on all 1,012 photographs of the main analysis.

The time is that of the model alone. Preparing the photograph and removing duplicate boxes are done on the computer. The
test program stops after 150 seconds, so a slow model can end with fewer than 100 runs.
To remove the files from the phone: `adb shell rm -r /data/local/tmp/litecariesnet`.
