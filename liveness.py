"""
liveness.py — active liveness check ("is a real, live person in front of the
camera?") for BaonTrack's face sign-up / login.

How it works (challenge-response with head turns):

  1. CALIBRATE  The person looks straight at the camera. We record how their
                nose sits between their eyes (the "yaw ratio") as a baseline
                and take a first face embedding.
  2. CHALLENGE  The app randomly asks for a sequence of head turns
                ("turn to YOUR left", "turn to YOUR right", ...). After each
                turn the person has to come back to centre.
  3. FINAL      A few more frontal embeddings are taken, and all of them must
                still match the first one — so nobody can swap in at the end.

Why a head turn beats a photo: the nose sticks out in front of the eye line.
When a real head turns, the nose slides sideways relative to the eyes, so the
yaw ratio changes. A flat photo or phone screen that is tilted or rotated
moves all its points together, so the ratio stays (almost) the same. The ratio
is measured along the eye line, so rolling/tilting a photo can't fake it either.

What it does NOT stop: a pre-recorded or deepfake VIDEO of the person turning
their head, or a 3D mask. The random challenge order makes replay harder, but
real banks add depth sensors / texture analysis on top of this.

Landmark order from YuNet (face row columns 4..13): right eye, left eye, nose
tip, right mouth corner, left mouth corner — "right" meaning the PERSON's right,
which is the left side of the raw camera image.
"""

import random
import threading
import time
from collections import deque

import cv2
import numpy as np

import face

# ---- tunables ------------------------------------------------------------
TURN_DELTA = 0.15        # how far the yaw ratio must move from baseline to count as a turn
RETURN_DELTA = 0.08      # how close to baseline counts as "back to centre"
HOLD_FRAMES = 3          # consecutive frames a turn / re-centre must hold (filters landmark jitter)
CALIB_FRAMES = 8         # steady frontal frames needed for the baseline
CALIB_MAX_SPREAD = 0.06  # baseline frames may not wobble more than this
N_CHALLENGES = 3         # how many head turns are asked, in random order
FINAL_SAMPLES = 3        # frontal embeddings taken at the end
SAMPLE_GAP_S = 0.4       # minimum time between those samples
TIMEOUT_S = 40.0         # whole check must finish within this long
SHOW_DEBUG = True        # draw the live yaw number on the video (handy for tuning the thresholds)


def yaw_ratio(face_row: np.ndarray) -> float:
    """Where the nose sits between the eyes, measured along the eye line and
    divided by the eye distance. ~0 when facing the camera; positive when the
    person turns to THEIR left, negative to their right. Roll-invariant."""
    right_eye, left_eye, nose = face_row[4:6], face_row[6:8], face_row[8:10]
    axis = left_eye - right_eye
    dist = float(np.linalg.norm(axis))
    if dist < 1e-6:
        return 0.0
    mid = (right_eye + left_eye) / 2.0
    return float(np.dot(nose - mid, axis / dist) / dist)


class LivenessSession:
    """One liveness attempt. Thread-safe: the video callback feeds frames in
    with process(), while the Streamlit page polls snapshot()."""

    def __init__(self, rng=None, clock=time.monotonic, embed=None):
        self._rng = rng or random.SystemRandom()   # unpredictable, so a recording can't be prepared
        self._clock = clock
        self._embed = embed or face.embed_face
        self._lock = threading.Lock()

        self.sequence = [self._rng.choice(["left", "right"]) for _ in range(N_CHALLENGES)]
        self.phase = "calibrate"        # calibrate | challenge | recenter | final | passed | failed
        self.message = "Look straight at the camera"
        self.step = 0                   # challenges completed
        self.embeddings: list[np.ndarray] = []   # filled when passed: [start, final1, final2, ...]

        self._t0 = None
        self._calib = deque(maxlen=CALIB_FRAMES)
        self._r0 = 0.0
        self._start_emb = None
        self._final: list[np.ndarray] = []
        self._hold = 0
        self._last_sample_t = -1e9
        self._delta = 0.0               # latest yaw delta, for the debug overlay

    # ---- public -----------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "phase": self.phase,
                "message": self.message,
                "step": self.step,
                "total": len(self.sequence),
                "embeddings": list(self.embeddings),
            }

    def process(self, img_bgr: np.ndarray) -> np.ndarray:
        """Feed one camera frame; returns the annotated (mirrored) frame to display."""
        faces = face.detect_faces(img_bgr)
        self.update(faces, img_bgr)
        return self._render(img_bgr, faces)

    def update(self, faces: np.ndarray, img_bgr: np.ndarray) -> None:
        with self._lock:
            if self.phase in ("passed", "failed"):
                return
            now = self._clock()
            if self._t0 is None:
                self._t0 = now
            if now - self._t0 > TIMEOUT_S:
                self._fail("Time ran out. Press Try again and follow the instructions a bit faster.")
                return

            row, problem = self._pick_face(faces)
            if row is None:
                self.message = problem
                self._hold = 0
                if self.phase == "calibrate":
                    self._calib.clear()
                return

            r = yaw_ratio(row)
            if self.phase == "calibrate":
                self._do_calibrate(r, row, img_bgr)
                return
            delta = r - self._r0
            self._delta = delta
            if self.phase == "challenge":
                self._do_challenge(delta)
            elif self.phase == "recenter":
                self._do_recenter(delta)
            elif self.phase == "final":
                self._do_final(delta, row, img_bgr, now)

    # ---- phases (all called with the lock held) ----------------------------
    @staticmethod
    def _pick_face(faces):
        if len(faces) == 0:
            return None, "No face found — keep your face in the frame"
        if len(faces) > 1:
            return None, "Only one person should be in view"
        row = faces[0]
        if row[14] < face.MIN_DETECTION_SCORE:
            return None, "Face isn't clear — use better lighting"
        if row[2] < face.MIN_FACE_WIDTH_PX:
            return None, "Move a little closer to the camera"
        return row, ""

    def _do_calibrate(self, r, row, img):
        self._calib.append(r)
        self.message = "Look straight at the camera and hold still"
        if len(self._calib) < CALIB_FRAMES or (max(self._calib) - min(self._calib)) > CALIB_MAX_SPREAD:
            return
        self._r0 = float(np.median(self._calib))
        self._start_emb = self._embed(img, row)
        self._begin_next_challenge()

    def _begin_next_challenge(self):
        self._hold = 0
        if self.step >= len(self.sequence):
            self.phase = "final"
            self.message = "Great! Now look straight at the camera"
        else:
            self.phase = "challenge"
            self.message = f"Step {self.step + 1} of {len(self.sequence)}: turn your head to YOUR {self.sequence[self.step].upper()}"

    def _do_challenge(self, delta):
        wanted = self.sequence[self.step]
        signed = delta if wanted == "left" else -delta
        self._hold = self._hold + 1 if signed >= TURN_DELTA else 0
        if self._hold >= HOLD_FRAMES:
            self.step += 1
            self._hold = 0
            self.phase = "recenter"
            self.message = "Good — now face the camera again"

    def _do_recenter(self, delta):
        self._hold = self._hold + 1 if abs(delta) < RETURN_DELTA else 0
        if self._hold >= HOLD_FRAMES:
            self._begin_next_challenge()

    def _do_final(self, delta, row, img, now):
        if abs(delta) >= RETURN_DELTA or now - self._last_sample_t < SAMPLE_GAP_S:
            return
        self._final.append(self._embed(img, row))
        self._last_sample_t = now
        if len(self._final) < FINAL_SAMPLES:
            return
        # nobody may swap in mid-check: every final sample must match the first one
        if any(face.cosine_score(self._start_emb, e) < face.MATCH_THRESHOLD for e in self._final):
            self._fail("The face changed during the check. Try again.")
            return
        self.embeddings = [self._start_emb] + self._final
        self.phase = "passed"
        self.message = "Liveness check passed ✓"

    def _fail(self, msg):
        self.phase = "failed"
        self.message = msg

    # ---- drawing -----------------------------------------------------------
    def _render(self, img_bgr, faces):
        out = img_bgr.copy()
        snap = self.snapshot()
        color = {"passed": (0, 200, 0), "failed": (0, 0, 230)}.get(snap["phase"], (0, 200, 255))
        for f in faces:
            x, y, w, h = f[:4].astype(int)
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        out = cv2.flip(out, 1)            # mirror, like a selfie, so "left" feels natural
        H, W = out.shape[:2]
        scale = max(W / 960.0, 0.5)

        cv2.rectangle(out, (0, 0), (W, int(46 * scale)), (30, 30, 30), -1)
        msg = snap["message"].replace("✓", "").strip()
        cv2.putText(out, msg, (int(10 * scale), int(31 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * scale, (255, 255, 255), max(int(2 * scale), 1), cv2.LINE_AA)

        # progress bar: calibrate -> each turn -> final
        total_steps = len(self.sequence) + 1
        frac = 1.0 if snap["phase"] == "passed" else min(snap["step"] / total_steps, 0.95)
        bar_y = H - int(14 * scale)
        cv2.rectangle(out, (0, bar_y), (W, H), (60, 60, 60), -1)
        cv2.rectangle(out, (0, bar_y), (int(W * frac), H), color, -1)

        if SHOW_DEBUG and snap["phase"] in ("challenge", "recenter", "final"):
            cv2.putText(out, f"turn {self._delta:+.2f} (need {TURN_DELTA:.2f})", (int(10 * scale), bar_y - int(8 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (200, 200, 200), 1, cv2.LINE_AA)
        return out
