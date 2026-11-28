## AprilTag Ball Bounce

A ball-bounce game you play with AprilTags. Point a webcam at your desk, hold up one or more printed tags, and each tag becomes a solid platform in the game. A ball falls and bounces off them. Tilt, rotate or swing a tag in real life to bat the ball around.

The game is drawn on top of the live camera picture, so it looks like the ball is bouncing off the tags in your room.

---

## What it does

- Finds AprilTags in your webcam picture.
- Turns every tag it sees into a platform, using the tag's real outline. A tilted tag is a tilted platform.
- Simulates a ball with gravity, air resistance and wall bounces.
- Bounces the ball off the platforms. A tag that is moving or spinning when it hits adds speed to the ball.
- Draws a dotted line showing where the ball will go in the future.

---

## What you need
- A computer with a webcam | Windows, macOS or Linux. A USB webcam works too. |
- Python 3.9 or newer (Python 3.13 worked in testing)
- Printed AprilTags (Family `tag36h11`)

Python packages:

`opencv-python` - reads the camera, shows the window.
`numpy` - fast math on the tag corners.
`pygame` - the game drawing, masks and collisions.
`pupil-apriltags` - finds the AprilTags.
`tkinter` - Reads your screen size.

---

## Quick start

1. Open a terminal in the folder you downloaded.

2. Make a virtual environment (recommended) and install the packages.**

   ```powershell
   py -m venv venv
   venv\Scripts\activate
   pip install opencv-python numpy pygame pupil-apriltags
   ```

   macOS / Linux:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install opencv-python numpy pygame pupil-apriltags
   ```

3. Print a few tags

4. Run it.

---

### Controls

Click the video window first so it receives the keys.

`space` - put the ball back at the top.
`q` - quit (closing the window also works).

The bottom of the window shows how many tags are being tracked and the current frame rate.

How it works

 webcam ──► capture thread ──► detect thread ──► game loop (60 fps) ──► window
            (newest frame)     shrink the frame,   platforms follow tags,
                               find tags           ball moves, draw layer,
                                                   blend onto the picture
1. **Capture thread** reads the webcam as fast as it delivers frames and keeps only the newest one, so the picture never falls behind.
2. **Detect thread** shrinks that frame once (to `GAME_W` pixels wide), turns it black and white, and finds the tags. The same small frame is used for display.
3. **Game loop** runs at `GAME_FPS`:
   - makes a platform for each new tag and removes platforms whose tag has been gone for a moment,
   - eases each platform toward its tag and works out how fast it is moving and spinning,
   - cuts the frame into small steps and moves the platforms and ball together, so fast tags can't skip through the ball,
   - predicts the ball's path,
   - draws everything on a see-through layer and blends it over the camera picture.

### The physics in short
- The ball is always moving: air resistance slows it but it never goes below a minimum speed or above a maximum.
- The ball bounces off all four edges of the screen. There are no goals or score.
- Collisions use pixel masks. When the ball overlaps a platform it is pushed out, then bounced.
- The bounce is arcade-style: the ball leaves **straight away from the surface** it hit, at the speed it arrived with, plus 30% of the platform's own movement.

---

## Settings

All the settings are in one block near the top of `apriltag_pygame_bounce_fast.py`. Open it in any text editor, change a value, save, and run the program again.

| Setting | Default | What it does |
|---|---|---|
| `CAPTURE_W`, `CAPTURE_H` | 1920, 1080 | size requested from the camera |
| `CAPTURE_FPS` | 30 | frame rate requested from the camera |
| `GAME_W` | 1280 | width of the game, detection picture and window. Bigger = sharper and tags found from farther away, but slower |
| `GAME_FPS` | 60 | how often the game updates and redraws |
| `HIT_SCALE` | 1.0 | size of the platform compared to the tag. Try 1.3 for easier hits |
| `PLATFORM_HOLD` | 0.25 | seconds a platform stays after its tag disappears |
| `PLATFORM_FOLLOW_TIME` | 0.03 | seconds a platform takes to catch up with its tag. 0 = jumps straight to it |
| `PLATFORM_VEL_SMOOTH` | 0.5 | smooths platform speed. 1 = no smoothing |
| `DEBUG` | True | draws outlines around the ball and platforms |
| `BASE_GRAVITY`, `BASE_BALL_SPEED`, `BASE_MAX_BALL_SPEED`, `AIR_RESISTANCE`, `PLATFORM_INFLUENCE` | see file | the game feel (tuned for a screen 500 px tall, scaled automatically) |
| `SUBSTEPS` | 10 | tiny steps per game frame. More = more accurate, slower |

### Optional ball picture
If a file called `jumpy.png` is in a folder named `assets` next to the script, it is used as the ball. If not, a plain yellow ball is drawn.

---

## Known limitations

- Detection runs on the shrunk picture (`GAME_W` wide), so tags far from the camera are harder to find than at full resolution.
- Only the `tag36h11` family is set up by default.
- One platform per tag ID: two tags with the same ID at once count as one.
- Performance depends on your computer and camera. The program was developed and checked with a simulated camera, so real-world frame rates will vary.

---

## Credits

- [AprilTag](https://april.eecs.umich.edu/software/apriltag) visual fiducials, from the APRIL Robotics Laboratory at the University of Michigan, via the [`pupil-apriltags`](https://github.com/pupil-labs/apriltags) Python bindings.
- [OpenCV](https://opencv.org/) for the camera and video window.
- [pygame](https://www.pygame.org/) for the game drawing and collision masks.
