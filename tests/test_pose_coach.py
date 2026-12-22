"""Run with python -m unittest discover -s tests."""
import unittest
from types import SimpleNamespace
from pose_coach import movement_cues


class CuesTest(unittest.TestCase):
    def setUp(self):
        self.body = [SimpleNamespace(x=.5, y=.5, visibility=1.) for _ in range(33)]
        for i,x,y in [(11,.65,.25),(12,.35,.25),(23,.60,.55),(24,.40,.55),
                      (13,.8,.25),(14,.20,.25),(15,.8,.1),(16,.29,.1)]:
            self.body[i].x, self.body[i].y = x,y

    def cue(self, pose='UtkataKonasana', joint='Right elbow', confident=True):
        return movement_cues(pose, self.body, 500, 500, [{'joint':joint}], confident)[0]

    def test_own_right_and_left_are_not_camera_coordinates(self):
        self.assertIn('Move your right hand slightly to the right', self.cue())
        for point in self.body:
            point.x = 1-point.x
        self.assertIn('Move your right hand slightly to the right', self.cue())
        self.body[16].x = .9
        self.assertIn('Move your right hand slightly to the left', self.cue())

    def test_ambiguous_direction_uses_landmarks(self):
        self.body[24].x = .6
        self.assertIn('directly above your elbow',self.cue())
        self.assertNotIn('to the right', self.cue())

    def test_raised_or_lowered_arm(self):
        self.body[16].y = .45
        self.assertIn('Raise your right arm a little', self.cue('Veerabhadrasana','Right shoulder'))
        self.body[16].y = .08
        self.assertIn('Lower your right arm a little', self.cue('Veerabhadrasana','Right shoulder'))

    def test_occluded_or_uncertain_pose_has_no_direction_guess(self):
        self.assertIn('Stay still', self.cue(confident=False))
        self.body[16].visibility = .1
        self.assertNotIn('to the right',self.cue())
        self.body[23].visibility = .1
        self.assertIn('can’t see',self.cue())

    def test_aligned_and_uncertain_do_not_speak_numbers(self):
        for confident in (True,False):
            cue = movement_cues('Triangle', self.body,500,500,[],confident)[0]
            self.assertNotRegex(cue,r'[0-9°]')
            self.assertEqual('Hold this position' in cue,confident)

    def test_butterfly_tells_each_side_which_way_to_move(self):
        self.body[13].x = self.body[11].x
        self.body[14].x = self.body[12].x
        cues = movement_cues('BaddhaKonasana', self.body, 500, 500,
                             [{'joint':'Left shoulder'}, {'joint':'Right shoulder'}], True)
        self.assertIn('to the left',cues[0])
        self.assertIn('to the right',cues[1])
        self.assertNotRegex(' '.join(cues),r'[0-9°]')

    def test_warrior_knee_uses_the_persons_direction(self):
        self.body[25].x, self.body[25].y = .76, .62
        self.body[27].x, self.body[27].y = .80, .91
        self.assertIn("Move your left knee slightly to the left", self.cue("Veerabhadrasana", "Left knee"))
        self.body[27].x = .67
        self.assertIn("Move your left knee slightly to the right", self.cue("Veerabhadrasana", "Left knee"))
        self.body[27].visibility = .3
        self.assertNotIn("knee", self.cue("Veerabhadrasana", "Left knee"))
