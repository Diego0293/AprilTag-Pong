import os

# pygame only draws off-screen here, so it doesn't need a real window.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import math
import threading
import time

import cv2
import numpy as np
import pygame
from pupil_apriltags import Detector


# =============================================================== SETTINGS

# Camera settings. 1080p is fine, 4K causes lag.
CAPTURE_W = 1920
CAPTURE_H = 1080
CAPTURE_FPS = 30

# Screen settings
GAME_W = 1280               # game width in pixels. The height follows the camera's shape.
GAME_FPS = 60
FULLSCREEN = False
MIRROR = True               # True = flip the camera left to right, like a mirror
WINDOW_SCALE = 1.0          # window size compared to the game size (only when not fullscreen)

# Ball settings
# These numbers are for a 500 pixel tall screen. They get scaled to the real screen below.
BASE_GRAVITY = 50         # how fast the ball speeds up downward
BASE_BALL_SPEED = 200       # slowest the ball can go, and the serve speed
BASE_MAX_BALL_SPEED = 1000  # fastest the ball can go
BASE_BALL_SIZE = 75         # ball width in pixels
AIR_RESISTANCE = 0.1        # slows the ball down a little over time

# Collision settings
# Each frame is split into this many small steps so a fast paddle
# can't jump past the ball in a single frame
SUBSTEPS = 10

# Platform settings
# Each tag gets a paddle this big (same as V6), centered on the tag and turning with it.
# These are for a 500 pixel tall screen, scaled below. Bigger = easier to hit.
BASE_PADDLE_WIDTH = 150
BASE_PADDLE_HEIGHT = 200
PLATFORM_HOLD = 0.25            # seconds a platform stays after its tag disappears
PLATFORM_FOLLOW_TIME = 0.03     # seconds to catch up to the tag. 0 = jump straight to it.
PLATFORM_VEL_SMOOTH = 0.5       # 1 = no smoothing, lower = smoother platform speed
PLATFORM_INFLUENCE = 0.3        # how much of the platform's speed is added to the ball
BASE_MAX_PLATFORM_SPEED = 4000  # ignore platform speeds above this (detection glitches)
MAX_PLATFORM_ROT_SPEED = 2000   # same idea for spinning, in degrees per second

# Paddle look. True = draw assets/platform.png with a team-colored outline. False = filled team-colored bar.
# Collision always uses the paddle's rectangle, never the image's pixels.
PADDLE_IMAGE = True
PADDLE_IMAGE_ROTATION = 0       # extra degrees to turn the paddle if it sits sideways or upside down on the tag
TEAM_OUTLINE_WIDTH = 3          # thickness of the team-colored outline around the image

# Team settings
LEFT_TEAM_IDS = [0, 1, 2, 3, 4]
RIGHT_TEAM_IDS = [5, 6, 7, 8, 9]
SHOW_NEUTRAL_TAGS = True        # True = other tags are gray obstacles. False = other tags are ignored.

# Scoring settings
WIN_SCORE = 7
SERVE_DELAY = 1.5               # seconds the ball waits before each serve
SERVE_X = 0.25                  # serve spot, as a fraction of the screen width from the scoring team's edge
SERVE_Y = 0.3                   # serve spot, as a fraction of the screen height from the top

# Prediction settings
PREDICTION_TIME = 1.0           # how many seconds ahead the dotted line looks
PREDICTION_STEPS = 120          # how many dots it draws
TRAJECTORY_ALPHA = 110          # how see-through the dots are (0 = invisible, 255 = solid)

# Colors (red, green, blue)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LEFT_COLOR = (255, 90, 60)
RIGHT_COLOR = (60, 150, 255)
NEUTRAL_COLOR = (160, 160, 160)
PLATFORM_ALPHA = 140            # how see-through the platform fill is (0-255)
EDGE_TINT_ALPHA = 50            # how see-through the team edge tint is (0-255)
BASE_EDGE_TINT_WIDTH = 25

# Debug settings. True = draw the hit areas.
DEBUG = True

# Folder next to this script that holds jumpy.png and platform.png
ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


# =============================================================== SETUP

# Tag detector, using every CPU core
num_cores = os.cpu_count() or 1
cv2.setNumThreads(num_cores)
detector = Detector(families="tag36h11", nthreads=num_cores)

# Camera. MJPG keeps 1080p fast. A buffer of 1 keeps only the newest frame, so there's less lag.
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_W)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
camera.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

cam_w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
cam_h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Camera resolution:", cam_w, "x", cam_h)

# Game size, and SCALE so the game feels the same at any size
SCREEN_WIDTH = GAME_W
SCREEN_HEIGHT = int(GAME_W * cam_h / cam_w)
SCALE = SCREEN_HEIGHT / 500.0

GRAVITY = BASE_GRAVITY * SCALE
BALL_SPEED = BASE_BALL_SPEED * SCALE
MAX_BALL_SPEED = BASE_MAX_BALL_SPEED * SCALE
MAX_PLATFORM_SPEED = BASE_MAX_PLATFORM_SPEED * SCALE
BALL_SIZE = int(BASE_BALL_SIZE * SCALE)
PADDLE_WIDTH = int(BASE_PADDLE_WIDTH * SCALE)
PADDLE_HEIGHT = int(BASE_PADDLE_HEIGHT * SCALE)
BALL_RADIUS = BALL_SIZE / 2
EDGE_TINT_WIDTH = int(BASE_EDGE_TINT_WIDTH * SCALE)
TRAJECTORY_DOT = max(2, int(2 * SCALE))

# pygame needs a window before it can load images. This one is 1 pixel and never shown.
pygame.display.init()
pygame.display.set_mode((1, 1))
pygame.font.init()

# The game is drawn on this see-through layer, then put on top of the camera picture.
screen = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)

# Fonts. None = pygame's built-in font.
score_font = pygame.font.Font(None, int(110 * SCALE))
message_font = pygame.font.Font(None, int(70 * SCALE))
small_font = pygame.font.Font(None, int(26 * SCALE))


# Load images
def load_ball_image():
    # Use assets/jumpy.png. If it's missing, draw a plain yellow ball instead.
    path = os.path.join(ASSET_DIR, "jumpy.png")
    try:
        image = pygame.image.load(path).convert_alpha()
        return pygame.transform.scale(image, (BALL_SIZE, BALL_SIZE))
    except (FileNotFoundError, pygame.error):
        print("assets/jumpy.png not found, drawing a plain ball instead")
        image = pygame.Surface((BALL_SIZE, BALL_SIZE), pygame.SRCALPHA)
        center = BALL_SIZE // 2
        pygame.draw.circle(image, (255, 200, 0), (center, center), center)
        pygame.draw.circle(image, (40, 40, 40), (center, center), center, max(2, BALL_SIZE // 12))
        return image


def load_platform_image():
    # Use assets/platform.png, sized like the V6 paddle.
    # If it's missing, return None and the filled bar is drawn instead.
    path = os.path.join(ASSET_DIR, "platform.png")
    try:
        image = pygame.image.load(path).convert_alpha()
        return pygame.transform.scale(image, (PADDLE_WIDTH, PADDLE_HEIGHT))
    except (FileNotFoundError, pygame.error):
        print("assets/platform.png not found, drawing filled shapes instead")
        return None


jumpy_image = load_ball_image()
platform_image = load_platform_image()


# =============================================================== BALL PHYSICS

# Apply air resistance while keeping the speed between the minimum and maximum
def apply_air_resistance(vel_x, vel_y, delta_time):

    speed = math.sqrt(vel_x ** 2 + vel_y ** 2)

    if speed == 0:
        return BALL_SPEED / math.sqrt(2), -BALL_SPEED / math.sqrt(2)

    # Apply air resistance
    drag_factor = max(0, 1 - AIR_RESISTANCE * delta_time)
    new_speed = speed * drag_factor

    # Enforce minimum and maximum speed
    new_speed = max(BALL_SPEED, min(new_speed, MAX_BALL_SPEED))

    # Preserve velocity direction
    scale = new_speed / speed

    return vel_x * scale, vel_y * scale


# Calculate platform velocity at the ball's position (moving + spinning)
def calculate_platform_velocity(platform, x, y):

    # Distance from platform center to ball center
    rx = x - platform.center_x
    ry = y - platform.center_y

    # Convert angular velocity to radians per second
    omega = math.radians(platform.angular_velocity)

    # Rotational velocity. The screen's y axis points down, which is why the signs look flipped.
    rotational_vel_x = omega * ry
    rotational_vel_y = -omega * rx

    # Combine linear and rotational velocity
    return platform.vel_x + rotational_vel_x, platform.vel_y + rotational_vel_y


# Find the platform edge closest to the ball center
def find_closest_edge(px, py, platform):
    # Returns: distance to the edge, the closest point on it (qx, qy),
    # the edge's outward direction (nx, ny), and whether the ball center is inside the shape.
    # Returns None if the shape is too small to have edges.

    quad = platform.quad
    best = None
    inside = True

    # Look at each of the four edges, from corner a to corner b
    for i in range(4):
        ax = quad[i][0]
        ay = quad[i][1]
        bx = quad[(i + 1) % 4][0]
        by = quad[(i + 1) % 4][1]

        edge_x = bx - ax
        edge_y = by - ay
        length_sq = edge_x * edge_x + edge_y * edge_y

        if length_sq < 1e-9:
            continue

        length = math.sqrt(length_sq)

        # Direction straight out of this edge. Flip it if it points toward the platform center.
        nx = edge_y / length
        ny = -edge_x / length
        mid_x = (ax + bx) / 2
        mid_y = (ay + by) / 2
        if nx * (mid_x - platform.center_x) + ny * (mid_y - platform.center_y) < 0:
            nx = -nx
            ny = -ny

        # If the ball center is on the outer side of any edge, it is not inside
        if (px - ax) * nx + (py - ay) * ny > 0:
            inside = False

        # Closest point on this edge. t = 0 is corner a, t = 1 is corner b.
        t = ((px - ax) * edge_x + (py - ay) * edge_y) / length_sq
        t = max(0.0, min(1.0, t))
        qx = ax + t * edge_x
        qy = ay + t * edge_y
        dist = math.hypot(px - qx, py - qy)

        if best is None or dist < best[0]:
            best = (dist, qx, qy, nx, ny)

    if best is None:
        return None

    return best[0], best[1], best[2], best[3], best[4], inside


# Calculate bounce direction and velocity
def calculate_bounce(vel_x, vel_y, normal_x, normal_y,
                     platform_vel_x, platform_vel_y):

    # Calculate relative ball velocity
    relative_vel_x = vel_x - platform_vel_x
    relative_vel_y = vel_y - platform_vel_y

    # Preserve relative speed
    speed = math.sqrt(relative_vel_x ** 2 + relative_vel_y ** 2)

    # Leave straight out of the surface, plus some of the platform's speed
    vel_x = normal_x * speed + platform_vel_x * PLATFORM_INFLUENCE
    vel_y = normal_y * speed + platform_vel_y * PLATFORM_INFLUENCE

    return vel_x, vel_y


# Check one platform, push the ball out of it and bounce if needed.
# The ball is a circle and the platform is a 4-corner shape.
def handle_platform_collision(x, y, vel_x, vel_y, platform):

    # Quick check: skip the platform if the ball is nowhere near its box
    if x + BALL_RADIUS < platform.min_x or x - BALL_RADIUS > platform.max_x:
        return x, y, vel_x, vel_y
    if y + BALL_RADIUS < platform.min_y or y - BALL_RADIUS > platform.max_y:
        return x, y, vel_x, vel_y

    edge = find_closest_edge(x, y, platform)
    if edge is None:
        return x, y, vel_x, vel_y

    dist, qx, qy, edge_nx, edge_ny, inside = edge

    if inside:
        # Ball center is inside the shape: push it out through the closest edge
        normal_x = edge_nx
        normal_y = edge_ny
        push = BALL_RADIUS + dist

    elif dist < BALL_RADIUS:
        # Ball center is outside but the circle overlaps: push away from the closest point
        if dist > 1e-6:
            normal_x = (x - qx) / dist
            normal_y = (y - qy) / dist
        else:
            normal_x = edge_nx
            normal_y = edge_ny
        push = BALL_RADIUS - dist

    else:
        # Not touching
        return x, y, vel_x, vel_y

    # Move the ball just far enough to stop touching
    x += normal_x * push
    y += normal_y * push

    # Get platform velocity at the ball
    platform_vel_x, platform_vel_y = calculate_platform_velocity(platform, x, y)

    # Only bounce if the ball is moving into the platform
    relative_vel_x = vel_x - platform_vel_x
    relative_vel_y = vel_y - platform_vel_y

    if relative_vel_x * normal_x + relative_vel_y * normal_y < 0:
        vel_x, vel_y = calculate_bounce(
            vel_x,
            vel_y,
            normal_x,
            normal_y,
            platform_vel_x,
            platform_vel_y
        )

    return x, y, vel_x, vel_y


# Ball class. x and y are the ball's center.
class Ball:

    def __init__(self, x, y, vel_x, vel_y):

        self.x = float(x)
        self.y = float(y)

        self.vel_x = vel_x
        self.vel_y = vel_y

    def move(self, delta_time, platforms):

        # Apply gravity
        self.vel_y += GRAVITY * delta_time

        # Apply air resistance
        self.vel_x, self.vel_y = apply_air_resistance(
            self.vel_x,
            self.vel_y,
            delta_time
        )

        # Update position
        self.x += self.vel_x * delta_time
        self.y += self.vel_y * delta_time

        # Bounce off the top and bottom. The left and right sides are open, that's where points are scored.
        if self.y - BALL_RADIUS < 0:
            self.y = BALL_RADIUS
            self.vel_y = abs(self.vel_y)

        if self.y + BALL_RADIUS > SCREEN_HEIGHT:
            self.y = SCREEN_HEIGHT - BALL_RADIUS
            self.vel_y = -abs(self.vel_y)

        # Platform collisions
        for platform in platforms:
            self.x, self.y, self.vel_x, self.vel_y = handle_platform_collision(
                self.x,
                self.y,
                self.vel_x,
                self.vel_y,
                platform
            )

    # Has the ball fully left the screen? Returns "left", "right" or None.
    def exit_side(self):

        if self.x + BALL_RADIUS < 0:
            return "left"

        if self.x - BALL_RADIUS > SCREEN_WIDTH:
            return "right"

        return None

    def draw(self):

        rect = jumpy_image.get_rect(center=(round(self.x), round(self.y)))
        screen.blit(jumpy_image, rect)

        if DEBUG:
            pygame.draw.circle(screen, WHITE, (round(self.x), round(self.y)), round(BALL_RADIUS), 2)


# Make a ball at the serve spot of the team that is serving, aimed at the other team
def make_serve_ball(side):

    if side == "left":
        x = SCREEN_WIDTH * SERVE_X
        direction = 1
    else:
        x = SCREEN_WIDTH * (1 - SERVE_X)
        direction = -1

    y = SCREEN_HEIGHT * SERVE_Y

    # Up and toward the other team at BALL_SPEED
    vel_x = direction * BALL_SPEED / math.sqrt(2)
    vel_y = -BALL_SPEED / math.sqrt(2)

    return Ball(x, y, vel_x, vel_y)


# =============================================================== PREDICTION

# Predict the future path by moving a copy of the ball
def predict_trajectory(ball, platforms):

    positions = []

    # A copy, so the real ball isn't touched
    copy = Ball(ball.x, ball.y, ball.vel_x, ball.vel_y)

    dt = PREDICTION_TIME / PREDICTION_STEPS

    for i in range(PREDICTION_STEPS):

        copy.move(dt, platforms)

        # Stop once the ball would leave the screen
        if copy.exit_side() is not None:
            break

        positions.append((round(copy.x), round(copy.y)))

    return positions


# Draw predicted trajectory with a green to red color gradient
def draw_trajectory(positions):

    for i, position in enumerate(positions):

        # 0 = now, 1 = PREDICTION_TIME from now
        progress = i / max(1, PREDICTION_STEPS - 1)

        if progress < 0.5:
            # Green to yellow
            blend = progress * 2
            red = int(255 * blend)
            green = 255
        else:
            # Yellow to red
            blend = (progress - 0.5) * 2
            red = 255
            green = int(255 * (1 - blend))

        # Fourth number is transparency
        color = (red, green, 0, TRAJECTORY_ALPHA)

        pygame.draw.circle(screen, color, position, TRAJECTORY_DOT)


# =============================================================== PLATFORMS

# Angle of a tag's first edge, in degrees (counter-clockwise on screen)
def quad_angle(quad):

    dx = quad[1][0] - quad[0][0]
    dy = quad[1][1] - quad[0][1]

    return math.degrees(math.atan2(-dy, dx))


# Shrink (x, y) to the limit if it's too big. The direction stays the same.
def clamp_vec(x, y, limit):

    size = math.hypot(x, y)

    if size > limit:
        return x * limit / size, y * limit / size

    return x, y


# Turn a tag's 4 corners into the 4 corners of a paddle rectangle,
# centered on the tag and turned to the same angle as the tag
def make_paddle_quad(tag_corners):

    # Middle of the tag
    center_x = float(tag_corners[:, 0].mean())
    center_y = float(tag_corners[:, 1].mean())

    # Angle of the tag's first edge, plus any extra turn from the settings
    angle = math.radians(quad_angle(tag_corners) + PADDLE_IMAGE_ROTATION)

    # Direction along the paddle (along_x, along_y) and straight across it (across_x, across_y).
    # The minus signs are there because the screen's y axis points down.
    along_x = math.cos(angle)
    along_y = -math.sin(angle)
    across_x = -along_y
    across_y = along_x

    half_w = PADDLE_WIDTH / 2
    half_h = PADDLE_HEIGHT / 2

    # Corners in order: first edge runs along the paddle, so quad_angle() gives the paddle's angle
    quad = np.zeros((4, 2))
    quad[0] = (center_x - along_x * half_w + across_x * half_h, center_y - along_y * half_w + across_y * half_h)
    quad[1] = (center_x + along_x * half_w + across_x * half_h, center_y + along_y * half_w + across_y * half_h)
    quad[2] = (center_x + along_x * half_w - across_x * half_h, center_y + along_y * half_w - across_y * half_h)
    quad[3] = (center_x - along_x * half_w - across_x * half_h, center_y - along_y * half_w - across_y * half_h)

    return quad


# Which team a tag is on: "left", "right" or "neutral"
def get_team(tag_id):

    if tag_id in LEFT_TEAM_IDS:
        return "left"

    if tag_id in RIGHT_TEAM_IDS:
        return "right"

    return "neutral"


# Platform class. Its shape is the tag's 4 corners (quad).
class Platform:

    def __init__(self, quad, team):

        self.team = team

        if team == "left":
            self.color = LEFT_COLOR
        elif team == "right":
            self.color = RIGHT_COLOR
        else:
            self.color = NEUTRAL_COLOR

        # Where the platform is now, and where it starts and ends this frame
        self.quad = quad.copy()
        self.start_quad = quad.copy()
        self.target_quad = quad.copy()

        # Linear velocity
        self.vel_x = 0.0
        self.vel_y = 0.0

        # Angular velocity (degrees per second)
        self.angular_velocity = 0.0

        self.update_bounds()

    # Recalculate the center and the box around the platform from its corners
    def update_bounds(self):

        xs = self.quad[:, 0]
        ys = self.quad[:, 1]

        self.center_x = float(xs.mean())
        self.center_y = float(ys.mean())

        self.min_x = float(xs.min())
        self.max_x = float(xs.max())
        self.min_y = float(ys.min())
        self.max_y = float(ys.max())

    # The tag is visible: work out where the platform goes this frame and how fast it's moving
    def set_target(self, latest_quad, delta_time):

        # Move part of the way toward the tag, for smooth following
        if PLATFORM_FOLLOW_TIME <= 0:
            k = 1.0
        else:
            k = 1.0 - math.exp(-delta_time / PLATFORM_FOLLOW_TIME)

        self.start_quad = self.quad.copy()
        self.target_quad = self.quad + (latest_quad - self.quad) * k

        # Linear velocity, from how far the center moves
        target_center_x = float(self.target_quad[:, 0].mean())
        target_center_y = float(self.target_quad[:, 1].mean())

        raw_vel_x = (target_center_x - self.center_x) / delta_time
        raw_vel_y = (target_center_y - self.center_y) / delta_time

        # Angular velocity, from how far the angle turns. The % 360 picks the short way around.
        angle_change = quad_angle(self.target_quad) - quad_angle(self.quad)
        angle_change = (angle_change + 180) % 360 - 180
        raw_angular_velocity = angle_change / delta_time

        # Smooth the velocities, then ignore anything too fast to be real
        s = PLATFORM_VEL_SMOOTH
        self.vel_x = s * raw_vel_x + (1 - s) * self.vel_x
        self.vel_y = s * raw_vel_y + (1 - s) * self.vel_y
        self.vel_x, self.vel_y = clamp_vec(self.vel_x, self.vel_y, MAX_PLATFORM_SPEED)

        self.angular_velocity = s * raw_angular_velocity + (1 - s) * self.angular_velocity
        self.angular_velocity = max(-MAX_PLATFORM_ROT_SPEED,
                                    min(MAX_PLATFORM_ROT_SPEED, self.angular_velocity))

    # The tag is missing for a moment: keep the platform still
    def hold(self):

        self.start_quad = self.quad.copy()
        self.target_quad = self.quad.copy()

        self.vel_x = 0.0
        self.vel_y = 0.0
        self.angular_velocity = 0.0

    # Move part of the way from start to target
    # fraction = 0 is the start, fraction = 1 is the target
    def move_part_way(self, fraction):

        self.quad = self.start_quad + (self.target_quad - self.start_quad) * fraction
        self.update_bounds()

    def draw(self):

        points = []
        for corner in self.quad:
            points.append((float(corner[0]), float(corner[1])))

        if PADDLE_IMAGE and platform_image is not None:
            # Rotate the image to the paddle's angle and center it on the paddle (like V6)
            rotated = pygame.transform.rotate(platform_image, quad_angle(self.quad))
            rect = rotated.get_rect(center=(round(self.center_x), round(self.center_y)))
            screen.blit(rotated, rect)

            # Team-colored outline so players can tell whose paddle it is
            pygame.draw.lines(screen, self.color, True, points, TEAM_OUTLINE_WIDTH)
        else:
            # See-through filled bar in the team's color
            pygame.draw.polygon(screen, self.color + (PLATFORM_ALPHA,), points)

        if DEBUG:
            pygame.draw.lines(screen, WHITE, True, points, 1)


# =============================================================== CAMERA AND TAG DETECTION

# Reads the camera and finds tags on two background threads, so the game never waits for them
class Vision:

    def __init__(self, camera, detector):

        self.camera = camera
        self.detector = detector

        # The lock stops two threads from changing the shared data at the same moment
        self.lock = threading.Lock()
        self.new_frame = threading.Event()
        self.running = True
        self.error = None

        self.frame = None       # newest camera picture
        self.frame_count = 0    # goes up by 1 for every new picture
        self.result = None      # newest finished detection

    def start(self):

        threading.Thread(target=self.capture_loop, daemon=True).start()
        threading.Thread(target=self.detect_loop, daemon=True).start()

    def stop(self):

        self.running = False

    # Thread 1: keep reading the camera. Only the newest picture is kept.
    def capture_loop(self):

        while self.running:

            ok, frame = self.camera.read()

            if not ok:
                self.error = "Camera not working"
                break

            with self.lock:
                self.frame = frame
                self.frame_count += 1

            self.new_frame.set()

    # Thread 2: find the tags in the newest picture
    def detect_loop(self):

        last_count = 0

        while self.running:

            self.new_frame.wait(0.5)
            self.new_frame.clear()

            with self.lock:
                frame = self.frame
                count = self.frame_count

            if frame is None or count == last_count:
                continue

            last_count = count

            # Shrink the picture to the game size, then look for tags in black and white
            small = cv2.resize(frame, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            # Keep each tag's id and its four corners
            tags = {}
            for tag in self.detector.detect(gray):
                corners = tag.corners.astype(np.float64)

                if MIRROR:
                    # Flip the corners left to right to match the flipped picture.
                    # Flipping also reverses the corner order, so swap them back
                    # (0 <-> 1 and 2 <-> 3) to keep the paddle the right way up.
                    flipped = np.zeros((4, 2))
                    flipped[0] = (SCREEN_WIDTH - corners[1][0], corners[1][1])
                    flipped[1] = (SCREEN_WIDTH - corners[0][0], corners[0][1])
                    flipped[2] = (SCREEN_WIDTH - corners[3][0], corners[3][1])
                    flipped[3] = (SCREEN_WIDTH - corners[2][0], corners[2][1])
                    corners = flipped

                tags[tag.tag_id] = corners

            # Mirrored tags can't be read, so the picture is flipped only after the tags are found
            if MIRROR:
                small = cv2.flip(small, 1)

            with self.lock:
                self.result = (small, tags, time.perf_counter(), count)

    # The game calls this to get the newest result (None until the first one is ready)
    def latest(self):

        with self.lock:
            return self.result


# Put the game layer on top of the camera picture
def compose(frame_bgr, tags):

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # In debug mode, outline every tag the camera sees in red
    if DEBUG:
        for tag_id in tags:
            cv2.polylines(rgb, [tags[tag_id].astype(np.int32)], True, (255, 0, 0), 2)

    # backdrop shares its pixels with rgb, so blitting the game onto it draws straight into rgb
    backdrop = pygame.image.frombuffer(rgb, (SCREEN_WIDTH, SCREEN_HEIGHT), "RGB")
    backdrop.blit(screen, (0, 0))
    del backdrop

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# =============================================================== DRAWING THE GAME

# Draw text centered at (x, y) with a dark shadow so it's readable over the camera picture
def draw_text(text, font, color, x, y):

    shadow = font.render(text, True, BLACK)
    words = font.render(text, True, color)

    offset = max(2, int(3 * SCALE))
    screen.blit(shadow, shadow.get_rect(center=(x + offset, y + offset)))
    screen.blit(words, words.get_rect(center=(x, y)))


# Team edge tints and the center line
def draw_field():

    pygame.draw.rect(screen, LEFT_COLOR + (EDGE_TINT_ALPHA,),
                     (0, 0, EDGE_TINT_WIDTH, SCREEN_HEIGHT))
    pygame.draw.rect(screen, RIGHT_COLOR + (EDGE_TINT_ALPHA,),
                     (SCREEN_WIDTH - EDGE_TINT_WIDTH, 0, EDGE_TINT_WIDTH, SCREEN_HEIGHT))

    middle = SCREEN_WIDTH // 2
    pygame.draw.line(screen, WHITE + (90,), (middle, 0), (middle, SCREEN_HEIGHT), 2)


# Scores at the top center, in each team's color
def draw_scoreboard(left_score, right_score):

    middle = SCREEN_WIDTH // 2
    y = int(55 * SCALE)
    gap = int(70 * SCALE)

    draw_text(str(left_score), score_font, LEFT_COLOR, middle - gap, y)
    draw_text("-", score_font, WHITE, middle, y)
    draw_text(str(right_score), score_font, RIGHT_COLOR, middle + gap, y)


# =============================================================== WINDOW

cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL)

if FULLSCREEN:
    cv2.setWindowProperty("Webcam", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
else:
    cv2.resizeWindow("Webcam", int(SCREEN_WIDTH * WINDOW_SCALE), int(SCREEN_HEIGHT * WINDOW_SCALE))


# =============================================================== MAIN GAME LOOP

# Platforms, and what we know about each tag (all keyed by tag id)
platforms = {}          # tag id -> Platform
latest_quad = {}        # tag id -> newest corners seen
latest_stamp = {}       # tag id -> last time the tag was seen
current_ids = set()     # tags in the newest detection
last_count = 0

# Game state. game_state is "serving", "playing" or "game_over".
left_score = 0
right_score = 0
serve_side = "left"
game_state = "serving"
serve_timer = SERVE_DELAY
message = "GET READY"
ball = make_serve_ball(serve_side)

# Frame timing
frame_budget = 1.0 / GAME_FPS
last_t = time.perf_counter()
prev_loop_start = last_t
frame_time_avg = frame_budget

# Start the camera and tag detection in the background
vision = Vision(camera, detector)
vision.start()

running = True

while running:

    loop_start = time.perf_counter()

    # ---- keys
    key = cv2.waitKey(1) & 0xFF

    # q quits, and so does closing the window
    if key == ord("q") or cv2.getWindowProperty("Webcam", cv2.WND_PROP_VISIBLE) < 1:
        running = False
        break

    # r starts a new game
    if key == ord("r"):
        left_score = 0
        right_score = 0
        serve_side = "left"
        game_state = "serving"
        serve_timer = SERVE_DELAY
        message = "NEW GAME"
        ball = make_serve_ball(serve_side)

    # space serves again without changing the score
    if key == ord(" ") and game_state != "game_over":
        game_state = "serving"
        serve_timer = SERVE_DELAY
        message = ""
        ball = make_serve_ball(serve_side)

    # Stop if the camera stopped working
    if vision.error:
        print(vision.error)
        break

    # ---- newest camera picture and tags
    result = vision.latest()
    if result is None:
        time.sleep(0.01)
        last_t = time.perf_counter()
        continue

    frame, tags, stamp, count = result

    now = time.perf_counter()
    delta_time = max(0.001, min(0.1, now - last_t))
    last_t = now

    # Only read the tags when the detection is new
    if count != last_count:
        last_count = count
        current_ids = set()

        for tag_id in tags:

            # Skip tags that aren't on a team, unless neutral tags are turned on
            if get_team(tag_id) == "neutral" and not SHOW_NEUTRAL_TAGS:
                continue

            # The paddle sits on the tag's middle and turns with the tag
            latest_quad[tag_id] = make_paddle_quad(tags[tag_id])
            latest_stamp[tag_id] = stamp
            current_ids.add(tag_id)

    # ---- update platforms
    # Make a platform for every newly seen tag
    for tag_id in current_ids:
        if tag_id not in platforms:
            platforms[tag_id] = Platform(latest_quad[tag_id], get_team(tag_id))

    # Remove platforms whose tag has been gone too long, follow visible tags, hold the rest.
    # list() makes a copy of the ids, so it's safe to delete while looping.
    for tag_id in list(platforms):

        if now - latest_stamp[tag_id] > PLATFORM_HOLD:
            del platforms[tag_id]
            del latest_quad[tag_id]
            del latest_stamp[tag_id]
            current_ids.discard(tag_id)

        elif tag_id in current_ids:
            platforms[tag_id].set_target(latest_quad[tag_id], delta_time)

        else:
            platforms[tag_id].hold()

    platform_list = list(platforms.values())

    # ---- serve countdown (the ball stays frozen until it ends)
    if game_state == "serving":
        serve_timer -= delta_time
        if serve_timer <= 0:
            game_state = "playing"
            message = ""

    # ---- move platforms and ball together in small steps
    step_time = delta_time / SUBSTEPS
    scorer = None

    for step in range(SUBSTEPS):

        fraction = (step + 1) / SUBSTEPS

        for platform in platform_list:
            platform.move_part_way(fraction)

        if game_state == "playing" and scorer is None:
            ball.move(step_time, platform_list)

            # Leaving through the left edge is a point for RIGHT, and the other way around
            side = ball.exit_side()
            if side == "left":
                scorer = "right"
            elif side == "right":
                scorer = "left"

    # ---- scoring
    if scorer is not None:

        if scorer == "left":
            left_score += 1
        else:
            right_score += 1

        serve_side = scorer
        ball = make_serve_ball(serve_side)

        if left_score >= WIN_SCORE or right_score >= WIN_SCORE:
            game_state = "game_over"
            message = scorer.upper() + " TEAM WINS"
        else:
            game_state = "serving"
            serve_timer = SERVE_DELAY
            message = scorer.upper() + " SCORES!"

    # ---- draw the game on the see-through layer
    screen.fill((0, 0, 0, 0))

    draw_field()

    for platform in platform_list:
        platform.draw()

    if game_state != "game_over":
        draw_trajectory(predict_trajectory(ball, platform_list))
        ball.draw()

    draw_scoreboard(left_score, right_score)

    if message != "":
        if game_state == "game_over":
            draw_text(message, message_font, WHITE, SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
            draw_text("press R to play again", small_font, WHITE,
                      SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + int(55 * SCALE))
        else:
            draw_text(message, message_font, WHITE, SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)

    # Frame rate, tag count and key help at the bottom
    frame_time_avg = 0.95 * frame_time_avg + 0.05 * (loop_start - prev_loop_start)
    prev_loop_start = loop_start
    fps = 1.0 / max(frame_time_avg, 1e-6)

    help_text = ("tags " + str(len(platforms)) + "   " + str(round(fps)) + " fps   "
                 + "[space] re-serve   [r] new game   [q] quit")
    draw_text(help_text, small_font, WHITE, SCREEN_WIDTH // 2, SCREEN_HEIGHT - int(20 * SCALE))

    # ---- put the game on top of the camera picture and show it
    visible_tags = {}
    for tag_id in current_ids:
        if tag_id in tags:
            visible_tags[tag_id] = tags[tag_id]

    out = compose(frame, visible_tags)
    cv2.imshow("Webcam", out)

    # Wait out the rest of the frame
    spare = frame_budget - (time.perf_counter() - loop_start)
    if spare > 0:
        time.sleep(spare)


# =============================================================== SHUTDOWN

vision.stop()
camera.release()
cv2.destroyAllWindows()
cv2.waitKey(1)
pygame.quit()