import unittest,tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np
from vfh_ppo.config import Config
from vfh_ppo.env import FormationEnv,SCENARIOS
from vfh_ppo.ppo import PPO,gae,MLP,gaussian_logp
from vfh_ppo.train import train

class ReferenceTests(unittest.TestCase):
    def test_observations(self):
        for s in SCENARIOS:
            e=FormationEnv(s)
            self.assertEqual(e.observe().shape,(6 if s=="exchange" else 3,29))
            self.assertTrue(((e.lidar()>=0)&(e.lidar()<=1)).all())
            self.assertEqual(e.neighbors.shape,(e.n,2))
    def test_lidar_hit(self):
        e=FormationEnv()
        e.p=np.array([[0.,0.],[-10.,-10.],[-10.,10.]])
        e.heading=np.zeros(3)
        angle=e.sectors[9]
        e.obstacles=np.array([[5*np.cos(angle),5*np.sin(angle),1.]])
        self.assertAlmostEqual(e.lidar()[0,9],.4,places=7)
    def test_dynamics_bounds(self):
        for mode in ("pure","hybrid"):
            e=FormationEnv(mode=mode)
            a=np.ones((3,2))
            _,r,_,info=e.step(a)
            self.assertTrue(np.all(e.vel<=e.cfg.amax*e.cfg.dt+1e-10))
            self.assertTrue(np.all(np.abs(e.omega)<=e.cfg.wmax))
            self.assertAlmostEqual(r,sum(info["terms"].values()))
    def test_dynamic_obstacle(self):
        e=FormationEnv()
        old=e.obstacles[-1,0]
        e.step(np.zeros((3,2)))
        self.assertAlmostEqual(e.obstacles[-1,0],old-.5*e.cfg.dt)
    def test_collision(self):
        e=FormationEnv("confinement")
        e.obstacles=np.array([[*e.p[0],3.]])
        _,_,done,info=e.step(-np.ones((3,2)))
        self.assertTrue(done and info["collision"])
    def test_seed(self):
        a,b=[FormationEnv(seed=12,randomize=True) for _ in range(2)]
        np.testing.assert_array_equal(a.obstacles,b.obstacles)
    def test_gae_terminal_and_truncated(self):
        r=np.ones((2,1)); v=np.zeros_like(r); nv=np.ones_like(r)*2
        terminal=np.array([[0.],[1.]])
        done=np.ones_like(r)
        a,_=gae(r,v,nv,terminal,done,gamma=.5)
        np.testing.assert_allclose(a[:,0],[2.,1.])
    def test_gradient(self):
        rng=np.random.default_rng(1)
        net=MLP([3,5,2],rng);x=rng.normal(size=(4,3))
        y,cache=net.forward(x);g=rng.normal(size=y.shape)
        analytic=net.backward(g,cache)[0][0,0]
        p=net.params[0]; old=p[0,0];h=1e-6
        p[0,0]=old+h;plus=(net.forward(x)[0]*g).sum()
        p[0,0]=old-h;minus=(net.forward(x)[0]*g).sum()
        p[0,0]=old
        self.assertAlmostEqual(analytic,(plus-minus)/(2*h),places=6)
    def test_ppo_checkpoint_and_update(self):
        cfg=replace(Config(),horizon=8,epochs=1,batch_size=8)
        with tempfile.TemporaryDirectory() as d:
            before=PPO(cfg,2)
            after=train("pure","static_dynamic",16,2,Path(d),cfg)
            self.assertFalse(np.array_equal(before.actor.params[0],after.actor.params[0]))
            other=PPO(cfg,0);other.load(Path(d)/"policy.npz")
            o=FormationEnv().observe()
            np.testing.assert_array_equal(after.act(o,True)[0],other.act(o,True)[0])

if __name__=="__main__":unittest.main()
