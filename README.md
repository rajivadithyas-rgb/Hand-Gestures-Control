# Hand Gesture Control (C++)

Control your Windows PC with hand gestures from a webcam. The app tracks one hand with MediaPipe's palm detector and hand landmark models (run through OpenCV DNN in plain C++), turns the hand shape into one of six symbols, and treats short **sequences** of symbols as commands: media keys, browser tabs, window switching and scrolling.

No single gesture triggers an action by accident. The app ignores you until you arm it, and a sequence that doesn't match a command is cancelled immediately.

<!-- Add a demo GIF here, for example: ![demo](docs/demo.gif) -->

## How this was built

This project was built with AI assistance. Most of the code was written with Claude (Anthropic). I chose the gesture alphabet and the command table, set up the build on my machine, and tested and tuned it on my own camera. The hand-tracking pipeline is a C++ port of the reference implementation in the OpenCV Zoo (see [Credits](#credits)).

## How it works

1. **Palm detector** (192x192 ONNX model): finds the most likely palm in the frame and gives 7 key points.
2. **Rotate and crop**: the palm key points give the hand's tilt, so the hand is rotated upright and cropped.
3. **Hand landmark model** (224x224 ONNX model): returns 21 landmarks for the hand. The code maps them back onto the camera frame.
4. **Finger rules**: simple geometry on the landmarks (is each fingertip farther from the wrist than its middle joint, how close are the thumb and index tips) gives a finger pattern.
5. **Symbols**: the pattern becomes one of six symbols. A symbol counts once it wins 4 of the last 5 frames and is held for 0.3 s.
6. **Sequence engine**: symbols are collected into a short sequence and looked up in a command table. A sequence that can't lead to any command is cancelled right away; a half-entered one is dropped after 1.5 s.
7. **Input**: matching commands are sent to Windows with `SendInput`.

## Gestures

| Letter | Gesture | Fingers |
|---|---|---|
| `O` | Open palm | index, middle, ring and pinky up |
| `F` | Fist | all four fingers down |
| `P` | Peace | index and middle up |
| `I` | Point | index only |
| `C` | Pinch | thumb tip touches index tip, other fingers down |
| `K` | OK sign | thumb tip touches index tip, other three fingers up |

## Using it

- **Arm:** hold an open palm for 1 second. Nothing else is recognized until the app is armed.
- **Disarm:** hold a fist for 1 second.
- **Commands:** while armed, make two symbols in a row (hold each for about 0.3 s).

| Sequence | Action |
|---|---|
| `P O` | Play / pause |
| `P I` / `P F` | Next / previous track |
| `P C` / `P K` | Volume up / down |
| `C I` / `C F` | Next / previous browser tab |
| `C O` | Alt+Tab |
| `C P` | Back (Alt+Left) |
| `C K` | Refresh (F5) |
| `O K` | Show desktop (Win+D) |
| `O I` | Screenshot (Win+Shift+S) |
| `O C` | Esc |
| `O P` | Scroll mode |

**Scroll mode:** hold a point to scroll up, hold a pinch to scroll down, and hold an open palm to leave the mode.

The command table lives in the `SequenceEngine` constructor in `main.cpp`, so it is easy to change.

### Controls window

A small `controls` window has two sliders:
- **Scroll speed:** 0.2 to 20 wheel ticks per second.
- **Keys 0=dry 1=live:** at 0 (the default) the app recognizes sequences and names them on screen, but sends nothing. Move it to 1 to send real keys. Practice in dry-run mode first.

### Quitting

Press `q` or Esc in the camera window, close the window, or press `Ctrl+Alt+Q` from anywhere.

## Requirements

- Windows 10 or 11 and a webcam
- Visual Studio Build Tools with the "Desktop development with C++" workload (MSVC and CMake)
- [vcpkg](https://github.com/microsoft/vcpkg)
- OpenCV 4 with the `dnn` module

```
vcpkg install "opencv4[core,dnn,highgui,jpeg,png,dshow,msmf,win32ui,thread]:x64-windows"
```

## Models

Download these two ONNX files into a `models/` folder in the project root (check the license on each page):

- Palm detection: <https://huggingface.co/opencv/palm_detection_mediapipe> (`palm_detection_mediapipe_2023feb.onnx`)
- Hand landmarks: <https://huggingface.co/opencv/handpose_estimation_mediapipe> (`handpose_estimation_mediapipe_2023feb.onnx`)

The models are not included in this repository.

## Build and run

```
cmake -B build -DCMAKE_TOOLCHAIN_FILE=C:/dev/vcpkg/scripts/buildsystems/vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Release
.\build\Release\gesture.exe
```

Change the vcpkg path to wherever you cloned it. Use a Release build: a Debug build is much slower.

## Known limitations

- Recognition is somewhat slow and unreliable. Both models run on every frame on the CPU, and the finger rules are simple.
- Pinch and OK sign are the shakiest symbols. `kPinchDist` and `kPinchReach` at the top of `main.cpp` were tuned on one camera and may need adjusting; the on-screen `pinch` and `reach` values help with that.
- Only one hand is tracked.
- Windows only. Keys go to whichever window has focus, and Windows ignores injected input for windows running as administrator.
- Once armed, the app stays armed until you disarm it. Holding an open palm to the camera for a second arms it, so keep an eye on the `ARMED` label.
- Plain hand shapes only: no swipes or other motion gestures yet.

## Troubleshooting

- **The exe is blocked on launch:** Windows Smart App Control blocks unsigned programs that you build yourself. It can be turned off in Windows Security, but it can't be turned back on without resetting Windows, so decide for yourself.
- **"Can't read ONNX file":** a model is missing, in the wrong folder, or a broken download. Check that both files are in `models/` and are a few MB each.
- **The camera window is black or "no camera":** close other apps that use the webcam, and check Settings > Privacy & security > Camera.

## Ideas for later

- Dictation with whisper.cpp, started and stopped by a gesture
- Record-and-train custom gestures
- Skip the palm detector while the hand is already being tracked, to speed it up
- A "bunch" gesture (all fingertips together)

## Credits

- Palm detection and hand landmark models: Google [MediaPipe](https://github.com/google-ai-edge/mediapipe), via the ONNX conversions in the [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
- The pre- and post-processing here (anchors, box decoding, rotated crop, landmark mapping) is ported to C++ from the OpenCV Zoo reference implementation (Apache 2.0).
- [OpenCV](https://opencv.org/) for vision and DNN inference.
- Code written with the help of Claude (Anthropic).

## License

MIT, see `LICENSE`. (Add the file before publishing, or change this line.)
