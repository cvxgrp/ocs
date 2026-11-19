"""Resident ADMM with complete checks at70,210,490,1050,2170,4096.

Only the initial geometric segment differs from the qualified ten-step
schedule. No iterate, tolerance, recovery or acceptance equation changes.
The check at each point applies the family's selected criterion (relative
residuals by default, the certified gap with accuracy="objective_gap").
"""
import time
import numpy as np
from .imaging_streamed import ImagingReturn
from .imaging_hybrid_resident import ResidentHybrid as ResidentBase


class ResidentHybrid70(ResidentBase):
    def solve(self,*,max_updates=512,seconds=1200,observer=None):
        if self._used:raise RuntimeError('family invocation consumed')
        if max_updates<0 or seconds<=0:raise ValueError('invalid budget')
        self._used=True;t0=time.monotonic();done=0;segment=70;strongest=None;history=[]
        # A single owned zero-start invocation. Only raw f32 state initializes
        # the second phase; the f64 assessment result feeds acceptance only.
        self.upload()
        while self.parent_updates<3100 and time.monotonic()-t0<seconds:
            self.advance(100);self.parent_updates+=100
        raw=self.freeze()
        for array in raw:array.flags.writeable=False
        gap=self.accuracy=='objective_gap'
        parent_report,parent_dual=self._point_report(raw)
        self.parent_report=parent_report
        if observer is not None:observer(-self.parent_updates,raw,parent_dual,parent_report)
        if parent_report['accepts'] or time.monotonic()-t0>=seconds:
            self.final_state=None
            return self._imaging_return(raw[0],parent_dual,(raw[2],raw[3]),0,parent_report,
                'criterion' if parent_report['accepts'] else 'time_budget',())
        if gap and parent_report['certificate']['valid']:strongest=(parent_report,parent_dual)
        x=raw[0];grid=x.reshape(self.shape)
        q=np.zeros((*self.shape,3),np.float32)
        q[:-1,:,:,0]=grid[1:]-grid[:-1]
        q[:,:-1,:,1]=grid[:,1:]-grid[:,:-1]
        q[:,:,:-1,2]=grid[:,:,1:]-grid[:,:,:-1]
        v=raw[3]/np.float32(self.beta)
        state=(x,q,v);initial_candidate=raw;del raw,grid
        termination='iteration_limit'
        while True:
            if done==0:
                candidate=initial_candidate;initial_candidate=None
                report,dual=parent_report,parent_dual
                parent_dual=None  # strongest owns the retained witness when valid
            else:
                candidate=self._candidate(state)
                report,dual=self._point_report(candidate)
            if gap and strongest is not None and (not report['certificate']['valid'] or strongest[0]['certificate']['d_lower']>report['certificate']['d_lower']):
                report,dual=self.assess(candidate,supplied=strongest[1]);report['retained_previous_lower']=True
            if gap and report['certificate']['valid']:strongest=(report,dual)
            history.append(dict(iterations=done,**{k:v for k,v in report.items() if k!='work'}))
            if observer is not None and done>0:observer(done,candidate,dual,report)
            if report['accepts']:termination='criterion';break
            if done>=max_updates or time.monotonic()-t0>=seconds:
                termination='iteration_limit' if done>=max_updates else 'time_budget';break
            target=min(max_updates,done+segment);del candidate
            self._resume(state);del state
            while done<target and time.monotonic()-t0<seconds:
                self._advance_admm();done+=1
            state=self._park();segment*=2
        self.final_state=state
        return self._imaging_return(candidate[0],dual,(candidate[2],candidate[3]),done,report,
            termination,tuple(history))
