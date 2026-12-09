"""Float32 split ADMM on the no-DC quotient, with streamed TV state.

Development only. Minimize .5||Fx-b||²+lambda||q||2,1 subject to q=Dx.
No nonnegative iterate is assumed internally: an actual f32 constant shift
prepares each returned candidate, which is checked on the original model.
Each check (after the 3100-update PDHG parent, then at 10, 30, 70, ... ADMM
updates) applies StreamingImaging's selected criterion to the candidate
(x, w = beta v): the relative residuals by default, the certified gap with
accuracy="objective_gap".

STRUCTURE-USING (Miria, 2026-12-08).  This hybrid and every class derived from
it use the imaging operators' known Fourier structure, not only their products:
the ADMM x-update applies F^T F through the sampling symbol in the rfft basis,
preconditions conjugate gradients with the analytic inverse of the periodic
Laplacian-plus-mask symbol, and adds the rank-one term z.mean() for the
constant null direction of the no-DC model.  The PDHG parent, its steps and the
stopping test are products only (StreamingImaging).  The operator-only
contract of the paper does not cover these classes.
"""
import math
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .imaging_streamed import StreamingImaging,ImagingReturn


class HybridImaging(StreamingImaging):
    #: Not covered by the operator-only contract (module docstring).
    structure_using = True

    def __init__(self,shape,idx,b,*,lam=.02,slab_bytes=256<<20,accuracy=None,tol=1e-3):
        # accuracy/tol: StreamingImaging's acceptance option (relative residuals by default).
        super().__init__(shape,idx,b,lam=lam,slab_bytes=slab_bytes,primal_weight=.25,
                         accuracy=accuracy,tol=tol)
        self.beta=float(np.float32(.1))
        self.cg_tolerance=1e-6;self.cg_limit=256
        self._admm=None;self.cg_history=[];self.gauge_history=[];self.parent_updates=0
        self._build_admm()

    def _build_admm(self):
        D,H,W=self.shape;n=self.n;T=self.T;slab=T*H*W;nh=n//2+1
        beta=self.beta;lam=self.lam;tol=self.cg_tolerance;limit=self.cg_limit
        def lap(z):
            v=z.reshape(D,H,W)
            dx=v[1:]-v[:-1];dy=v[:,1:]-v[:,:-1];dz=v[:,:,1:]-v[:,:,:-1]
            a=jnp.pad(dx,((1,0),(0,0),(0,0)))-jnp.pad(dx,((0,1),(0,0),(0,0)))
            a+=jnp.pad(dy,((0,0),(1,0),(0,0)))-jnp.pad(dy,((0,0),(0,1),(0,0)))
            a+=jnp.pad(dz,((0,0),(0,0),(1,0)))-jnp.pad(dz,((0,0),(0,0),(0,1)))
            return a.ravel()
        def action(z,sym):
            ftf=jnp.fft.irfft(jnp.fft.rfft(z,norm='ortho')*(jnp.float32(.5)*sym),n=n,norm='ortho')
            # Fix only the null constant direction; exact rhs has zero mean.
            return ftf+beta*lap(z)+z.mean()
        self.normal=jax.jit(action)
        def precondition(r,inv):
            return jnp.fft.irfft(jnp.fft.rfft(r,norm='ortho')*inv,n=n,norm='ortho')
        def cg(rhs,x,sym,inv):
            nb=jnp.linalg.norm(rhs);den=jnp.maximum(nb,jnp.finfo(jnp.float32).tiny)
            r=rhs-action(x,sym);z=precondition(r,inv);p=z;rz=r@z
            def cond(s):return (s[4]<limit)&(jnp.linalg.norm(s[1])>tol*den)
            def body(s):
                x,r,p,rz,it=s;ap=action(p,sym);pap=p@ap
                alpha=jnp.where(pap>0,rz/pap,jnp.float32(jnp.nan))
                x=x+alpha*p;r=r-alpha*ap;z=precondition(r,inv);rzn=r@z
                p=z+(rzn/rz)*p
                return x,r,p,rzn,it+1
            x,r,p,rz,it=lax.while_loop(cond,body,(x,r,p,rz,jnp.int32(0)))
            return x,it,jnp.linalg.norm(r)/den,jnp.linalg.norm(rhs-action(x,sym))/den
        self.cg=jax.jit(cg,donate_argnums=(0,1))
        self.admm_add=jax.jit(lambda buf,start,val:lax.dynamic_update_slice(
            buf,lax.dynamic_slice(buf,(start,),val.shape)+val,(start,)),donate_argnums=(0,))
        def dt(v,prev,last):
            vx=v[...,0]
            if last:vx=vx.at[-1].set(0)
            a=jnp.concatenate((prev[None],vx[:-1]),0)-vx
            dy=v[:,:-1,:,1];dz=v[:,:,:-1,2]
            a+=jnp.pad(dy,((0,0),(1,0),(0,0)))-jnp.pad(dy,((0,0),(0,1),(0,0)))
            a+=jnp.pad(dz,((0,0),(0,0),(1,0)))-jnp.pad(dz,((0,0),(0,0),(0,1)))
            return a
        def rhs_slab(q,v,prev,last):
            a=q-v
            return beta*dt(a,prev,last),a[-1,:,:,0]
        self.rhs_slab=jax.jit(rhs_slab,static_argnames=('last',))
        def update(x,q,v,plane,last):
            start=plane*H*W
            if last:
                z=lax.dynamic_slice(x,(start,),(slab,)).reshape(T,H,W)
                z=jnp.concatenate((z,z[-1:]),0)
            else:z=lax.dynamic_slice(x,(start,),(slab+H*W,)).reshape(T+1,H,W)
            gx=z[1:]-z[:-1]
            gy=jnp.pad(z[:T,1:]-z[:T,:-1],((0,0),(0,1),(0,0)))
            gz=jnp.pad(z[:T,:,1:]-z[:T,:,:-1],((0,0),(0,0),(0,1)))
            g=jnp.stack((gx,gy,gz),-1);t=g+v
            norm=jnp.linalg.norm(t,axis=-1)
            q=t*jnp.maximum(0.,1.-(lam/beta)/jnp.maximum(norm,jnp.finfo(jnp.float32).tiny))[...,None]
            return q,v+g-q
        self.admm_update=jax.jit(update,static_argnames=('last',),donate_argnums=(1,2))
        self.gather32=jax.jit(lambda spec,half,flip:(spec[half].real,jnp.where(flip,-spec[half].imag,spec[half].imag)))

    def _inverse_symbol(self):
        # Integer modulo keeps f32 trigonometric arguments within [0,pi].
        D,H,W=self.shape;n=self.n;nh=n//2+1
        inv=np.empty(nh,np.float32);sym=self._engine.sym2_host
        pi=np.float32(np.pi)
        for lo in range(0,nh,1<<20):
            hi=min(nh,lo+(1<<20));f=np.arange(lo,hi,dtype=np.int64)
            v=np.zeros(hi-lo,np.float32)
            for period in (n,D*H,D):
                arg=pi*(f%period).astype(np.float32)/np.float32(period)
                v+=np.float32(4)*np.sin(arg)**2
            value=np.float32(.5)*sym[lo:hi]+np.float32(self.beta)*v
            np.divide(np.float32(1),value,out=inv[lo:hi],where=value>0)
        inv[0]=np.float32(1)
        if not np.isfinite(inv).all() or np.min(inv)<=0:raise FloatingPointError('invalid preconditioner')
        return inv

    def _resume(self,state):
        x,q,v=state
        assert self._admm is None
        idx=jnp.asarray(self.idx.astype(np.int32));b=jnp.asarray(self.b)
        ftb=self.data_adjoint(b,idx)
        sym=jnp.asarray(self._engine.sym2_host,dtype=jnp.float32)
        inv=jnp.asarray(self._inverse_symbol())
        self._admm=(jnp.asarray(x),q,v,ftb,sym,inv)
        jax.block_until_ready((self._admm[0],ftb,sym,inv))

    def _advance_admm(self):
        x,q,v,ftb,sym,inv=self._admm
        rhs=jnp.array(ftb,copy=True);prev=jnp.zeros((self.shape[1],self.shape[2]),jnp.float32)
        for s in range(self.ns):
            lo=s*self.T;hi=lo+self.T
            val,prev=self.rhs_slab(jnp.asarray(q[lo:hi]),jnp.asarray(v[lo:hi]),prev,last=s==self.ns-1)
            rhs=self.admm_add(rhs,jnp.int32(lo*self.shape[1]*self.shape[2]),val.ravel())
        x,it,recursive,true=self.cg(rhs,x,sym,inv)
        it=int(it);recursive=float(recursive);true=float(true)
        self.cg_history.append(dict(iterations=it,recursive=recursive,true=true))
        if not math.isfinite(true) or true>1e-4:raise FloatingPointError('ADMM actual inner residual unresolved')
        for s in range(self.ns):
            lo=s*self.T;hi=lo+self.T
            qq,vv=self.admm_update(x,jnp.array(q[lo:hi],copy=True),jnp.array(v[lo:hi],copy=True),
                                   jnp.int32(lo),last=s==self.ns-1)
            q[lo:hi]=np.asarray(qq);v[lo:hi]=np.asarray(vv)
        self._admm=(x,q,v,ftb,sym,inv)

    def _park(self):
        x,q,v,ftb,sym,inv=self._admm
        host=np.array(x,copy=True)
        for arr in (x,ftb,sym,inv):arr.delete()
        self._admm=None
        return host,q,v

    def _candidate(self,state):
        x,q,v=state
        shifted=x.copy();shift=np.float32(max(0.,-float(shifted.min())))
        np.add(shifted,shift,out=shifted)
        if not np.isfinite(shifted).all() or shifted.min()<0:raise FloatingPointError('invalid gauge candidate')
        self.gauge_history.append(float(shift))
        spectrum=self.fft(jnp.asarray(x));u=np.empty_like(self.b);k=self.k
        for lo in range(0,k,1<<20):
            hi=min(k,lo+(1<<20));ii=self.idx[lo:hi]
            re,im=self.gather32(spectrum,jnp.asarray(np.minimum(ii,self.n-ii).astype(np.int32)),jnp.asarray(ii>self.n//2))
            u[lo:hi]=np.asarray(re)-self.b[lo:hi]
            u[k+lo:k+hi]=np.asarray(im)-self.b[k+lo:k+hi]
        del spectrum
        w=np.float32(self.beta)*v
        return shifted,None,u,w

    def solve(self,*,max_updates=512,seconds=1200,observer=None):
        if self._used:raise RuntimeError('family invocation consumed')
        if max_updates<0 or seconds<=0:raise ValueError('invalid budget')
        self._used=True;t0=time.monotonic();done=0;segment=10;strongest=None;history=[]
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
