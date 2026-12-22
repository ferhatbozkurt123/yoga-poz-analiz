"""Run from the project root with python -m unittest discover -s tests."""
import base64
import io
import unittest
from pathlib import Path
import numpy as np
import web_app


class CameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = web_app.app.test_client()
        cls.path = '/api/predict_frame'
        cls.image = Path(web_app.sample_map['Triangle']).read_bytes()

    def test_compact_frame_and_legacy_api(self):
        response = self.client.post(self.path, data=self.image, content_type='image/jpeg')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['pose'], 'Triangle')
        self.assertEqual(len(data['points']), 33)
        self.assertTrue(data['connections'])
        self.assertIn('coach', data)
        self.assertNotIn('annotated_image', data)
        old = self.client.post(self.path, json={'image':base64.b64encode(self.image).decode()})
        self.assertTrue(base64.b64decode(old.get_json()['annotated_image']).startswith(b'\xff\xd8'))

    def test_empty_and_corrupt_frames(self):
        for buf in [b'', b'invalid camera data']:
            response = self.client.post(self.path, data=buf, content_type='image/jpeg')
            self.assertEqual(response.status_code, 400)

    def test_network_uses_the_same_input_transformation(self):
        table = web_app.ideal_angles[web_app.angle_keys]
        scaled = web_app.scaler.transform(table)
        expected = web_app.model(scaled, training=False).numpy()
        fast = np.vstack([web_app.classify_live(np.asarray(
            (x - web_app.scaler.mean_) / web_app.scaler.scale_, dtype=np.float32
        )[None, :]).numpy() for x in table.values])
        np.testing.assert_allclose(fast, expected, atol=1e-6)

    def test_english_cues_and_angles(self):
        self.assertIn(b'<html lang="en">', self.client.get('/').data)
        sample = self.client.get('/api/sample/Veerabhadrasana').get_json()
        self.assertEqual(sample["pose_name"], "Warrior pose")
        self.assertIn("Left knee", sample["chart_data"]["labels"])
        self.assertIn("Move your left knee slightly to the left", sample["coach"][0])
        for item in sample["feedback"]:
            self.assertIn("reference angle", item["message"])

    def test_english_error_messages(self):
        response = self.client.get('/api/sample/unknown')
        self.assertEqual(response.get_json()['error'], 'Unknown pose.')
        response = self.client.post('/api/predict_upload', data={'image':(io.BytesIO(), 'empty.jpg')})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()['error'], 'Invalid image format.')
        response = self.client.post(self.path, data=b'', content_type='image/jpeg')
        self.assertEqual(response.get_json()['error'], 'Missing image data.')
