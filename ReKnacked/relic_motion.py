
import json
import math
from pathlib import Path
from types import SimpleNamespace

ASSETS = Path(__file__).resolve().parent / 'assets'

class RelicMotion:
    def __init__(self):
        data = json.loads((ASSETS / 'relic_layout.json').read_text())
        self.width, self.height = data['width'] + 24, data['height'] + 24
        seed = 127
        def rand():
            nonlocal seed
            seed = (seed * 1664525 + 1013904223) & 0xffffffff
            return seed / 4294967296
        self.parts = [SimpleNamespace(sx=sx,sy=sy,w=w,h=h,ax=x+12,ay=y+12,x=x+12,y=y+12,vx=0.,vy=0.,a=0.,va=0.,phase=rand()*6.283,phase2=rand()*6.283,rate=.55+rand()*.38,amp=4.5+rand()*3.4,tilt=.055+rand()*.065,fx=0.,fy=0.) for sx,sy,w,h,x,y in data['pieces']]
        self.links = []
        for i,p in enumerate(self.parts):
            for q in self.parts[i+1:]:
                dx,dy=q.ax-p.ax,q.ay-p.ay
                r=math.hypot(dx,dy)
                if r<57: self.links.append((p,q,dx,dy,r))
        self.t=0.
        self.acc=0.

    def advance(self, elapsed):
        self.acc += min(.05,max(0,elapsed))
        while self.acc>=1/120:
            self.step(1/120)
            self.acc-=1/120

    def step(self,dt):
        self.t+=dt
        t=self.t
        for p in self.parts:
            tx=p.ax+p.amp*(.8*math.sin(t*p.rate+p.phase)+.2*math.sin(t*.33+p.phase2))
            ty=p.ay+p.amp*(.85*math.cos(t*p.rate*.81+p.phase2)+.15*math.sin(t*.46+p.phase))
            p.fx=9*(tx-p.x)-4.6*p.vx
            p.fy=9*(ty-p.y)-4.6*p.vy
            target=p.tilt*math.sin(t*p.rate*.67+p.phase2)
            p.va+=(8*(target-p.a)-4.8*p.va)*dt
            p.a+=p.va*dt
        for p,q,dx,dy,r in self.links:
            sx,sy=q.x-p.x,q.y-p.y
            d=max(.01,math.hypot(sx,sy));near=r*.86
            repel=14*(near-d)/d if d<near else 0
            fx,fy=2.7*(sx-dx)-repel*sx,2.7*(sy-dy)-repel*sy
            p.fx+=fx;p.fy+=fy;q.fx-=fx;q.fy-=fy
        for p in self.parts:
            p.vx+=p.fx*dt;p.vy+=p.fy*dt;p.x+=p.vx*dt;p.y+=p.vy*dt
        left,right=self.parts[60:62]
        dx=right.x-left.x
        if dx<51:
            correction=(51-dx)/2
            left.x-=correction;right.x+=correction
            if left.vx>right.vx: left.vx=right.vx=(left.vx+right.vx)/2
