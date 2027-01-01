"""Equations (1)–(10), (16)–(24); see docs/REPRODUCTION.md."""
import numpy as np
from .config import Config

def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi

def triangle(side, heading=np.pi/4):
    # one vertex forward, centroid at origin
    local = np.array([[side/np.sqrt(3), 0],
                      [-side/(2*np.sqrt(3)), side/2],
                      [-side/(2*np.sqrt(3)), -side/2]])
    c, s = np.cos(heading), np.sin(heading)
    return local @ np.array([[c, s], [-s, c]])

def scenario(name, cfg):
    """Returns offsets, initial positions, goal slots, headings, circles, groups."""
    off = triangle(cfg.side)
    if name in ("static_dynamic", "confinement"):
        goal = np.array([50,50] if name == "static_dynamic" else [40,40])
        circles = ([(13,19,3), (19,13,3), (50,30,2)] if name == "static_dynamic"
                   else [(12,35,3),(13,25,3),(19,25,3),(25,13,3),
                         (25,19,3),(25,25,3),(35,12,3),(25,38,3),(38,25,3)])
        return off, off.copy(), goal + off, np.full(3,np.pi/4), circles, np.zeros(3,int)
    if name == "exchange":
        # Approximate Fig. 4: two rows of three slots, opposite headings.
        off = np.array([[0,0],[0,4],[0,-4], [0,0],[0,-4],[0,4]], float)
        start = off + np.array([[-6,20]]*3 + [[47,20]]*3)
        goal = off + np.array([[49,20]]*3 + [[0,20]]*3)
        return off,start,goal,np.array([0.]*3+[np.pi]*3),[],np.repeat([0,1],3)
    raise ValueError(f"Unknown scenario: {name}")

SCENARIOS = ("static_dynamic", "confinement", "exchange")

class FormationEnv:
    def __init__(self, scenario_name="static_dynamic", mode="hybrid", cfg=Config(), seed=0, randomize=False):
        if mode not in ("pure", "hybrid"):
            raise ValueError("mode must be pure or hybrid")
        self.name, self.mode, self.cfg = scenario_name, mode, cfg
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self.sectors = (np.arange(cfg.beams)+.5)*np.pi/cfg.beams-np.pi/2
        self.reset()

    def reset(self):
        c = self.cfg
        self.offsets,self.p,self.goals,self.heading,obs,self.groups = scenario(self.name,c)
        self.n = len(self.p)
        self.neighbors = np.array([[j for j in range(self.n) if j!=i and self.groups[j]==self.groups[i]]
                                   for i in range(self.n)])
        self.vel = np.zeros(self.n); self.omega = np.zeros(self.n)
        self.obstacles = np.asarray(obs, float).reshape(-1,3)
        if self.randomize:
            self.obstacles[:,:2] += self.rng.uniform(-c.obstacle_jitter,c.obstacle_jitter,self.obstacles[:,:2].shape)
            self.obstacles[:,2] = np.maximum(.1,self.obstacles[:,2]+self.rng.uniform(-c.radius_jitter,c.radius_jitter,len(obs)))
        self.initial_obstacles = self.obstacles.copy()
        self.t = 0
        self.d0 = max(np.linalg.norm(self.goals-self.p,axis=1).mean(),1e-6)
        self.done = False
        return self.observe()

    def lidar(self):
        c = self.cfg
        result = np.ones((self.n,c.beams))
        for i in range(self.n):
            # Analytic ray/circle intersections: obstacle footprints + other agents.
            idx = np.arange(self.n)!=i
            circles = np.concatenate((self.obstacles, np.column_stack((self.p[idx],np.full(idx.sum(),c.safety_radius)))))
            if not len(circles): continue
            delta = circles[:,:2]-self.p[i]
            angle = self.heading[i]+self.sectors
            rays = np.column_stack((np.cos(angle),np.sin(angle)))
            proj = rays @ delta.T
            d2 = (delta**2).sum(1)[None,:]-proj**2
            disc = circles[:,2]**2-d2
            root = np.sqrt(np.maximum(disc,0))
            entry, exit_ = proj-root,proj+root
            valid=(disc>=0)&(exit_>=0)
            hits=np.where(valid,np.maximum(entry,0),np.inf)
            result[i]=np.minimum(c.sensor_range,hits.min(axis=1))/c.sensor_range
        return result

    def observe(self):
        c=self.cfg
        rel=self.p[self.neighbors]-self.p[:,None,:]
        return np.concatenate((self.p/c.side, np.cos(self.heading)[:,None],np.sin(self.heading)[:,None],
                               self.vel[:,None]/c.vmax,(self.goals-self.p)/c.side,
                               rel.reshape(self.n,4)/c.side,self.lidar()),axis=1)

    def formation_errors(self):
        e=(self.p[self.neighbors]-self.p[:,None,:])-(self.offsets[self.neighbors]-self.offsets[:,None,:])
        h=wrap(self.heading[self.neighbors]-self.heading[:,None])
        return np.linalg.norm(e,axis=-1),np.abs(h)

    def clearances(self):
        d=np.linalg.norm(self.p[:,None,:]-self.p[None,:,:],axis=2)
        np.fill_diagonal(d,np.inf)
        ally=d.min(axis=1)-self.cfg.safety_radius
        obs=np.full(self.n,np.inf)
        if len(self.obstacles):
            obs=(np.linalg.norm(self.p[:,None,:]-self.obstacles[None,:,:2],axis=2)-self.obstacles[:,2]).min(axis=1)
        return np.minimum(ally,obs)

    def vfh(self):
        c=self.cfg
        d=self.lidar()
        density=np.where(d<1,np.exp(-c.tau*d),0)
        goal=wrap(np.arctan2((self.goals-self.p)[:,1],(self.goals-self.p)[:,0])-self.heading)
        cost=c.alpha*np.abs(wrap(self.sectors[None,:]-goal[:,None]))+c.beta*density
        return self.sectors[cost.argmin(axis=1)]

    def step(self, action):
        if self.done: raise RuntimeError("reset before another step")
        c=self.cfg
        a=np.asarray(action,float)
        if a.shape!=(self.n,2) or not np.isfinite(a).all() or np.max(np.abs(a))>1+1e-6:
            raise ValueError("action must be [n_agents,2] finite and tanh-squashed")
        old=np.linalg.norm(self.goals-self.p,axis=1)
        v=c.vmax*(a[:,0]+1)/2; w=c.wmax*a[:,1]
        if self.mode=="hybrid":
            # literal Eq. (24), then enforce bounds; see saturation caveat.
            v=c.vmax+c.kappa_v*v
            w=self.vfh()+c.kappa_w*w
        self.vel=np.clip(self.vel+np.clip(v-self.vel,-c.amax*c.dt,c.amax*c.dt),0,c.vmax)
        self.omega=np.clip(w,-c.wmax,c.wmax)
        self.p+=c.dt*self.vel[:,None]*np.column_stack((np.cos(self.heading),np.sin(self.heading)))
        self.heading=wrap(self.heading+c.dt*self.omega)
        self.t+=1
        if self.name=="static_dynamic":
            self.obstacles[-1,0]=max(self.initial_obstacles[-1,0]-40,
                                      self.initial_obstacles[-1,0]-.5*self.t*c.dt)
        new=np.linalg.norm(self.goals-self.p,axis=1)
        e,h=self.formation_errors()
        clear=self.clearances()
        collision=clear<c.safety_radius
        terms=dict(progress=float(c.kprogress*np.mean((old-new)*(2-new/self.d0))),
                   formation=float(-np.mean((c.kform_p*e+c.kform_h*h).sum(axis=1))),
                   time=-c.ktime*self.t,collision=float(-c.kcollide*collision.mean()))
        success=bool(np.all(new<=c.goal_tolerance) and not collision.any())
        terminated=success or bool(collision.any())
        truncated=self.t>=c.max_steps and not terminated
        self.done=terminated or truncated
        info=dict(terms=terms,success=success,collision=bool(collision.any()),
                  formation_error=float(e.mean()),min_clearance=float(clear.min()),
                  terminated=terminated,truncated=truncated)
        return self.observe(),float(sum(terms.values())),self.done,info
