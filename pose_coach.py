"""Short English movement cues from visible body landmarks, separate from the score."""
from math import hypot


# Model identifiers must remain stable for saved favorites and dataset paths.
POSE_NAMES = {
    "Vrukshasana": "Tree pose",
    "Triangle": "Triangle pose",
    "Natarajasana": "Dancer pose",
    "BaddhaKonasana": "Butterfly pose",
    "Veerabhadrasana": "Warrior pose",
    "Downward_dog": "Downward-facing dog",
    "UtkataKonasana": "Goddess pose",
    "ArdhaChandrasana": "Half Moon pose",
}

ANGLE_NAMES = (
    "Left elbow", "Right elbow", "Left shoulder", "Right shoulder",
    "Left knee", "Right knee", "Arm alignment", "Left hip",
    "Right hip", "Neck", "Left wrist", "Right wrist"
)

# MediaPipe Pose indices for each side of the person's body.
SIDES = (
    ("left", 11, 13, 15, 23, 25, 27),
    ("right", 12, 14, 16, 24, 26, 28),
)


def movement_cues(pose, landmarks, width, height, feedback, confident):
    if not confident:
        return ["I can’t quite tell which pose you’re holding. Stay still for a moment with your whole body in view."]

    # The classifier uses directed angles. For example, 225° and 135° can
    # describe equal bends on opposite sides. Never infer right/left or a
    # deeper bend from the sign of the angle difference alone.
    flagged = {f["joint"] for f in feedback}
    points = [(p.x * width, p.y * height) for p in landmarks]

    def visible(*indices):
        return all(landmarks[i].visibility >= .65 and
                   0 <= landmarks[i].x <= 1 and 0 <= landmarks[i].y <= 1
                   for i in indices)

    def distance(i, j):
        return hypot(points[i][0] - points[j][0], points[i][1] - points[j][1])

    def bent(a, b, c):
        # Compare reach with the length of the two adjoining segments.
        return distance(a, c) < .96 * (distance(a, b) + distance(b, c))

    if not visible(11, 12, 23, 24):
        return ["I can’t see your shoulders and hips clearly. Adjust the camera so your whole body is in view."]

    if not feedback:
        return ["That looks good. Hold this position."]

    torso = max(1, (distance(11, 23) + distance(12, 24)) / 2)
    # Establish the person's own right from both shoulders and hips. In a
    # profile or twisted view use relative landmarks instead of guessing.
    shoulders = points[12][0] - points[11][0]
    hips = points[24][0] - points[23][0]
    side_known = abs(shoulders) > .3 * torso and abs(hips) > .1 * torso and shoulders * hips > 0

    def shift(delta):
        if not side_known:
            return ""
        return "to the right" if delta * shoulders > 0 else "to the left"

    cues = []

    def add(text):
        if text not in cues:
            cues.append(text)

    if pose == "Vrukshasana" and visible(15, 16):
        if max(points[15][1], points[16][1]) < min(points[11][1], points[12][1]):
            if distance(15, 16) > .24 * torso:
                add("Bring your hands a little closer together above your head.")
        elif abs(points[15][1] - points[16][1]) > .2 * torso:
            side = "left" if points[15][1] > points[16][1] else "right"
            add(f"Raise your {side} hand a little so your hands are level.")

    for side, shoulder, elbow, wrist, hip, knee, ankle in SIDES:
        label = side.capitalize()
        outward = f"to the {side}" if side_known else "out to the side"
        arm = visible(shoulder, elbow, wrist)
        sx, sy = points[shoulder]
        ex, ey = points[elbow]
        wx, wy = points[wrist]
        arm_flag = bool({label + " shoulder", label + " elbow", "Arm alignment"} & flagged)
        if arm and arm_flag:
            if pose == "Veerabhadrasana":
                if abs(wy - sy) > .16 * torso:
                    verb = "Raise" if wy > sy else "Lower"
                    add(f"{verb} your {side} arm a little until your hand is level with your shoulder.")
                elif bent(shoulder, elbow, wrist):
                    add(f"Straighten your {side} elbow a little and reach {outward}.")
            elif pose == "UtkataKonasana":
                if abs(ey - sy) > .14 * torso:
                    verb = "Raise" if ey > sy else "Lower"
                    add(f"{verb} your {side} elbow a little until it’s level with your shoulder.")
                elif wy >= ey:
                    add(f"Lift your {side} hand so your wrist is above your elbow.")
                elif abs(ex - wx) > .13 * torso:
                    direction = shift(ex - wx)
                    if direction:
                        add(f"Move your {side} hand slightly {direction} so your wrist lines up over your elbow.")
                    else:
                        add(f"Bring your {side} wrist directly above your elbow.")
            elif pose in {"ArdhaChandrasana", "Triangle"}:
                if wy < sy and abs(wx - sx) > .14 * torso:
                    add(f"Reach your {side} hand straight up above your shoulder.")
                elif bent(shoulder, elbow, wrist):
                    add(f"Gently straighten your {side} elbow and reach a little farther.")
            elif pose == "BaddhaKonasana":
                if abs(ex - sx) < .1 * torso:
                    add(f"Move your {side} elbow a little farther {outward}.")
            elif pose == "Downward_dog" and bent(shoulder, elbow, wrist):
                add(f"Keep your {side} palm on the floor and gently straighten your elbow.")
            elif pose == "Natarajasana" and visible(27, 28):
                other_ankle = 28 if ankle == 27 else 27
                if points[ankle][1] > points[other_ankle][1] + .2 * torso:
                    add(f"Reach forward with your {side} arm, all the way through your fingertips.")
            elif pose == "Vrukshasana" and bent(shoulder, elbow, wrist) and wy < sy:
                add(f"Gently straighten your {side} elbow as you reach up.")

        if label + " knee" in flagged and visible(hip, knee, ankle):
            dx = points[ankle][0] - points[knee][0]
            if pose in {"UtkataKonasana", "Veerabhadrasana"} and bent(hip, knee, ankle):
                if abs(dx) > .1 * torso:
                    direction = shift(dx)
                    if direction:
                        add(f"Move your {side} knee slightly {direction} so it lines up with your ankle.")
                    else:
                        add(f"Gently bring your {side} knee over your ankle.")
            elif pose in {"Triangle", "ArdhaChandrasana"} and bent(hip, knee, ankle):
                add(f"Straighten your {side} leg a little without locking your knee.")
        if pose == "BaddhaKonasana" and label + " wrist" in flagged and visible(wrist, ankle):
            if distance(wrist, ankle) > .22 * torso:
                add(f"Bring your {side} hand a little closer to your {side} ankle.")

    if pose in {"Vrukshasana", "UtkataKonasana", "Veerabhadrasana", "BaddhaKonasana"}:
        offset = (points[23][0] + points[24][0] - points[11][0] - points[12][0]) / 2
        if abs(offset) > .18 * torso and side_known and {"Left hip", "Right hip"} & flagged:
            add(f"Shift your upper body slightly {shift(offset)} so your shoulders are over your hips.")

    if cues:
        return cues[:3]

    # A deviation from the dataset average need not imply a movement in
    # any particular direction. Give a single pose-specific reference.
    reminders = {
        "Veerabhadrasana": "Reach both arms out to the sides and keep your hands at shoulder height.",
        "Vrukshasana": "Pick a spot in front of you and keep your gaze steady.",
        "ArdhaChandrasana": "Reach your top hand toward the ceiling and stack your shoulders.",
        "Triangle": "Reach your top arm up so both arms form a straight line.",
        "Downward_dog": "Keep your palms on the floor and gently reach your hips back.",
        "BaddhaKonasana": "Keep the soles of your feet together and relax your shoulders.",
        "Natarajasana": "Slowly reach forward with your free arm.",
        "UtkataKonasana": "Keep your elbows level with your shoulders and point your fingertips up.",
    }
    return [reminders.get(pose, "Stay still for a moment while I check your pose again.")]
