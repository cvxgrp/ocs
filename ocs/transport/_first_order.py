"""OCS first-order lowering for positive-quadratic marginal OT.

Integrated from the qualified warm OT prototype without recurrence changes.
No optimizing initializer or native QDROT call.
All arrays are float32. Potentials here use the minimization saddle sign y;
the common maximization-dual assessor receives -y. Standard and accelerated
recurrences are explicit, separate policies. Checks never reset the state.
"""
import functools
import jax
import jax.numpy as jnp
from jax import lax
from . import _norm

def reference_step(state,cost,p,q,mu,accelerated):
    x,u,v,xb,tau,sigma,k=state
    un=u+sigma*(jnp.sum(xb,axis=1)-p)
    vn=v+sigma*(jnp.sum(xb,axis=0)-q)
    xn=jnp.maximum(x-tau*(cost+un[:,None]+vn[None,:]),0)/(1+tau*mu)
    theta=lax.rsqrt(1+2*mu*tau) if accelerated else jnp.float32(1)
    return xn,un,vn,xn+theta*(xn-x),tau*theta,sigma/theta,k+1

def tiled_update(x,cost,u,v,tau,mu,*,interpret=False):
    """One plan pass emits new X and both sets of tile partial sums.

    Each tile reads only its own X entries; aliasing its output is safe.
    Masking covers arbitrary rectangular tails. No atomics or hidden dual solve.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt
    m,n=x.shape;br,bc=32,128;nr=(m+br-1)//br;nc=(n+bc-1)//bc
    def kernel(xr,cr,ur,vr,tr,mur,xo,ro,co):
        ir=pl.program_id(0);ic=pl.program_id(1)
        rows=ir*br+jnp.arange(br);cols=ic*bc+jnp.arange(bc)
        mask=(rows[:,None]<m)&(cols[None,:]<n)
        old=plt.load(xr.at[rows[:,None],cols[None,:]],mask=mask,other=0)
        c=plt.load(cr.at[rows[:,None],cols[None,:]],mask=mask,other=0)
        uu=plt.load(ur.at[rows],mask=rows<m,other=0)
        vv=plt.load(vr.at[cols],mask=cols<n,other=0)
        t=tr[()];mu0=mur[()]
        new=jnp.where(mask,jnp.maximum(old-t*(c+uu[:,None]+vv[None,:]),0)/(1+t*mu0),0)
        plt.store(xo.at[rows[:,None],cols[None,:]],new,mask=mask)
        ro[ir,ic,jnp.arange(br)]=jnp.sum(new,axis=1)
        co[ir,ic,jnp.arange(bc)]=jnp.sum(new,axis=0)
    xn,rp,cp=pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct((m,n),jnp.float32),
            jax.ShapeDtypeStruct((nr,nc,br),jnp.float32),jax.ShapeDtypeStruct((nr,nc,bc),jnp.float32)),
        grid=(nr,nc),input_output_aliases={0:0},interpret=interpret,
        compiler_params=plt.CompilerParams(num_warps=4))(x,cost,u,v,tau,mu)
    r=jnp.sum(rp,axis=1).reshape(-1)[:m]
    c=jnp.sum(cp,axis=0).reshape(-1)[:n]
    return xn,r,c

def cached_step(state,cost,p,q,mu,accelerated,execution='xla'):
    x,u,v,r,c,rb,cb,tau,sigma,k=state
    un=u+sigma*(rb-p);vn=v+sigma*(cb-q)
    if execution in ('pallas','interpret'):
        xn,rn,cn=tiled_update(x,cost,un,vn,tau,mu,interpret=execution=='interpret')
    else:
        xn=jnp.maximum(x-tau*(cost+un[:,None]+vn[None,:]),0)/(1+tau*mu)
        rn=jnp.sum(xn,axis=1);cn=jnp.sum(xn,axis=0)
    theta=lax.rsqrt(1+2*mu*tau) if accelerated else jnp.float32(1)
    return xn,un,vn,rn,cn,rn+theta*(rn-r),cn+theta*(cn-c),tau*theta,sigma/theta,k+1

def initial_state(m,n,mu,*,reference=False,step_norm=None):
    # tau sigma ||K||^2 = 0.99 with ||K|| the power estimate of the marginal operator's norm
    # from its products (_norm.step_norm); a traced caller passes it in.
    nu=_norm.step_norm(m,n) if step_norm is None else step_norm
    tau=jnp.float32(1)/jnp.float32(mu);sigma=jnp.float32(.99)*jnp.float32(mu)/jnp.square(jnp.float32(nu))
    x=jnp.zeros((m,n),jnp.float32);u=jnp.zeros(m,jnp.float32);v=jnp.zeros(n,jnp.float32)
    if reference:return x,u,v,jnp.zeros((m,n),jnp.float32),tau,sigma,jnp.int32(0)
    return (x,u,v,jnp.zeros(m,jnp.float32),jnp.zeros(n,jnp.float32),
        jnp.zeros(m,jnp.float32),jnp.zeros(n,jnp.float32),tau,sigma,jnp.int32(0))

#: Largest number of plan entries in one row chunk of a Gram product of the start.
GRAM_CHUNK_ENTRIES = 1 << 24
#: Conjugate gradients of the start stop at this residual, relative to the first one.
START_CG_TOL = 1e-5
#: and after at most this many Gram products.
START_CG_MAX = 50


def gram_rows(m, n, chunk_entries=GRAM_CHUNK_ENTRIES):
    """``apply(ur, uc) = K (K^T (ur, uc))`` for the marginal operator K X = (X 1, X^T 1).

    It applies the adjoint K^T (ur, uc) = ur 1^T + 1 uc^T and then the forward
    product (row sums, column sums) to that, one row chunk at a time, so no
    m x n array is held. These are the operator's two products and nothing else:
    no property of K K^T is used.
    """
    rows = int(max(1, min(m, chunk_entries // max(n, 1))))
    chunks = (m + rows - 1) // rows
    padded = chunks * rows

    def apply(ur, uc):
        urp = jnp.pad(ur, (0, padded - m))

        def body(i, carry):
            r, c = carry
            i0 = i * rows
            ub = lax.dynamic_slice(urp, (i0,), (rows,))
            valid = (i0 + jnp.arange(rows)) < m
            z = jnp.where(valid[:, None], ub[:, None] + uc[None, :], 0)   # rows of K^T (ur, uc)
            r = lax.dynamic_update_slice(r, jnp.sum(z, axis=1), (i0,))     # K: row sums
            return r, c + jnp.sum(z, axis=0)                               # K: column sums
        r, c = lax.fori_loop(0, chunks, body,
                             (jnp.zeros(padded, ur.dtype), jnp.zeros(n, ur.dtype)))
        return r[:m], c
    return apply


def gram_start(kc_row, kc_col, p, q, mu, apply_gram, tol=START_CG_TOL, max_steps=START_CG_MAX):
    """Potentials y = (u, v) with K K^T y = -(K c + mu b), by conjugate gradients.

    With X >= 0 dropped, the minimizer of <c, X> + (mu/2)||X||^2 subject to
    K X = b = (p, q) is X = -(c + K^T y)/mu, where y solves this system. The
    operator is reached only through K c (one forward product, formed by the
    caller) and ``apply_gram`` (an adjoint product followed by a forward
    product). Conjugate gradients start at zero and stop when the residual
    falls to ``tol`` times the first one, or after ``max_steps`` products. The
    system is singular but consistent, so the iterates stay in the range of
    K K^T and K^T y is the same for every solution. Returns u, v and the
    number of Gram products.
    """
    def dot(a, b):
        return jnp.sum(a[0] * b[0]) + jnp.sum(a[1] * b[1])

    r = (-(kc_row + mu * p), -(kc_col + mu * q))
    y = (jnp.zeros_like(r[0]), jnp.zeros_like(r[1]))
    rr = dot(r, r)
    stop = (tol * tol) * rr

    def cond(s):
        return (s[3] > stop) & (s[4] < max_steps)

    def body(s):
        y, r, d, rr, k = s
        ad = apply_gram(*d)
        dad = dot(d, ad)
        alpha = jnp.where(dad > 0, rr / jnp.where(dad > 0, dad, 1), 0)
        y = (y[0] + alpha * d[0], y[1] + alpha * d[1])
        r = (r[0] - alpha * ad[0], r[1] - alpha * ad[1])
        rn = dot(r, r)
        beta = jnp.where(rr > 0, rn / jnp.where(rr > 0, rr, 1), 0)
        d = (r[0] + beta * d[0], r[1] + beta * d[1])
        return y, r, d, rn, k + 1
    y, _r, _d, _rr, k = lax.while_loop(cond, body, (y, r, r, rr, jnp.int32(0)))
    return y[0], y[1], k


@jax.jit
def centered_initial_state(cost,p,q,mu,step_norm=None):
    """Equality-constrained quadratic dual, before nonnegativity, from products.

    The potentials solve K K^T y = -(K c + mu b) by conjugate gradients
    (``gram_start``), with K reached only through its forward and adjoint
    products (Miria, 2026-12-09). The returned primal start remains zero.
    """
    m,n=cost.shape
    row=jnp.sum(cost,axis=1);col=jnp.sum(cost,axis=0)
    u,v,_=gram_start(row,col,p,q,mu,gram_rows(m,n))
    state=initial_state(m,n,mu,step_norm=step_norm)
    return (state[0],u,v,*state[3:])

def make_segment(accelerated=True,execution='xla',donate=True):
    """Dynamic cap: one executable reused without restart or reinitialization."""
    def segment(state,cost,p,q,mu,steps):
        def body(_,s):
            if execution=='reference':return reference_step(s,cost,p,q,mu,accelerated)
            return cached_step(s,cost,p,q,mu,accelerated,execution)
        return lax.fori_loop(0,steps,body,state)
    return jax.jit(segment,donate_argnums=(0,) if donate else ())

@jax.jit
def screening(state,cost,p,q,mu):
    """Cheap f32 observation only. Cannot award original accuracy."""
    x,u,v=state[:3]
    r=jnp.sum(x,axis=1)-p;c=jnp.sum(x,axis=0)-q
    marginal=jnp.sqrt((jnp.sum(r*r)+jnp.sum(c*c))/(jnp.sum(p*p)+jnp.sum(q*q)))
    primal=jnp.sum(cost*x)+mu/2*jnp.sum(x*x)
    vpos=jnp.maximum(-u[:,None]-v[None,:]-cost,0)
    dual=-jnp.dot(p,u)-jnp.dot(q,v)-jnp.sum(vpos*vpos)/(2*mu)
    rawgap=(primal-dual)/jnp.maximum(jnp.abs(primal),jnp.abs(dual))
    return marginal,rawgap,primal,dual
