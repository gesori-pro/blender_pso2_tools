"""Asset-free checks of the measured shadow sampler and depth conventions."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "shadow_math", Path(__file__).parents[1]/"pso2_tools/shadow_math.py")
shadow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shadow)


class ShadowMathTests(unittest.TestCase):
    def test_comparison_happens_before_filter(self):
        image = np.array(((0.,1.),(0.,1.)))
        self.assertAlmostEqual(float(shadow.compare_linear(image,np.array((.5,.5)),.6)),.5)
        self.assertFalse(.6 < image.mean())

    def test_comparison_is_strict_less_and_clamps(self):
        image = np.ones((2,2))*.5
        self.assertEqual(float(shadow.compare_linear(image,np.array((-2.,3.)),.5)),0.)
        self.assertEqual(float(shadow.compare_linear(image,np.array((-2.,3.)),.49)),1.)

    def test_far_shadow_fades_with_power_2_2(self):
        maps = [np.ones((2,2)) for _ in range(3)]
        projected = [np.array(((0.,0.,.5,1.),)) for _ in range(3)]
        value = shadow.lookup(maps,projected,np.zeros((1,2)),np.array((25.,)),(1.,5.,20.,30.))
        self.assertAlmostEqual(float(value[0]),.5**2.2)

    def test_before_shadow_start_is_unshadowed(self):
        maps = [np.ones((2,2)) for _ in range(3)]
        projected = [np.array(((0.,0.,.5,1.),)) for _ in range(3)]
        value = shadow.lookup(maps,projected,np.zeros((1,2)),np.array((.5,)),(1.,5.,20.,30.))
        self.assertEqual(float(value[0]),1.)

    def test_reverse_z_writes_nearest_depth(self):
        depth = np.zeros((16,16))
        clip = np.array(((-1.,-1.,.5,1.),(1.,-1.,.5,1.),(-1.,1.,.5,1.)))
        indices = np.array(((0,1,2),))
        shadow.rasterize(depth,clip,np.zeros((3,2)),indices,None,.502,False,0.,0.,32)
        shadow.rasterize(depth,clip*np.array((1.,1.,.5,1.)),np.zeros((3,2)),indices,None,.502,False,0.,0.,32)
        self.assertAlmostEqual(depth.max(),.5)

    def test_source_alpha_caster_cutoff(self):
        depth = np.zeros((16,16))
        clip = np.array(((-1.,-1.,.5,1.),(1.,-1.,.5,1.),(-1.,1.,.5,1.)))
        triangles = np.array(((0,1,2),))
        shadow.rasterize(depth,clip,np.zeros((3,2)),triangles,np.full((2,2),.501),.502,False,0.,0.,32)
        self.assertEqual(depth.max(),0.)
        shadow.rasterize(depth,clip,np.zeros((3,2)),triangles,np.full((2,2),.503),.502,False,0.,0.,32)
        self.assertAlmostEqual(depth.max(),.5)


if __name__ == "__main__":
    unittest.main()
