"""Deprecated compatibility shim: v29 designs attitude feedback by DARE."""
from dataclasses import dataclass,replace
import math
from steadybot.application.tuning.scenarios import zero_command
from steadybot.control.robot_controller import CompositeRobotController
@dataclass(frozen=True)
class BootstrapOutcome:
    config: object; viable: bool; recoverable: bool; score: float; results: tuple
class BalanceBootstrapService:
    def __init__(self,evaluator,*,full_search=False):self.e=evaluator;self.full=full_search
    def _candidate(self,c,pitch_scale,rate_scale,sign):return replace(c,motion=replace(c.motion,lqi=replace(c.motion.lqi,pitch_scale_rad=pitch_scale,pitch_rate_scale_rad_s=rate_scale)),balance=replace(c.balance,balance_actuation_sign=sign))
    def _eval(self,c):
        ds=(1,-1,3,-3,5,-5) if self.full else (1,-1,3,-3);dur=2.8 if self.full else 2.2
        rs=tuple(self.e.evaluate(controller=CompositeRobotController(c),command_at=zero_command,duration_s=dur,initial_pitch_rad=math.radians(d)) for d in ds)
        vals=[r.score for r in rs];score=max(vals)+.3*sum(vals)/len(vals);return score,all(r.bootstrap_viable for r in rs),all(not r.hard_failure for r in rs),rs
    def bootstrap(self,start,*,verbose=True):
        kps=(.06,.08,.10) if self.full else (.07,.08,.09);kds=(.75,1.0,1.25) if self.full else (.85,1.0,1.15)
        best=start;bs=float('inf');bv=br=False;rr=()
        if verbose:print('\n--- v23 wheel attitude bootstrap ---')
        for sign in (+1.,-1.):
            for kp in kps:
                for kd in kds:
                    c=self._candidate(start,kp,kd,sign);s,v,r,res=self._eval(c);rank=(0 if v else 1,0 if r else 1,s);old=(0 if bv else 1,0 if br else 1,bs)
                    if rank<old:
                        best,bs,bv,br,rr=c,s,v,r,res
                        if verbose:print(f'  best sign={sign:+.0f} Kp={kp:.2f} Kd={kd:.2f} score={s:.2f} viable={v} recoverable={r}')
        best=replace(best,profile_name='wheel-bootstrap-v23')
        if verbose:print(f'Selected: LQI pitchScale={best.motion.lqi.pitch_scale_rad:.4g}rad rateScale={best.motion.lqi.pitch_rate_scale_rad_s:.4g}rad/s score={bs:.3f}')
        return BootstrapOutcome(best,bv,br,float(bs),rr)
