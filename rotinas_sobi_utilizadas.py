import numpy as np

def spectral(C):
    v,U=np.linalg.eigh((C+C.T)/2)
    if v.min()<=0:raise ValueError('Covariancia nao positiva')
    return (U*np.sqrt(v))@U.T,(U*(1/np.sqrt(v)))@U.T

def off(A):return A-np.diag(np.diag(A))

def sobi(Cs,max_sweeps=100,tol=1e-12):
    A=np.array(Cs,copy=True);p=A.shape[1];Q=np.eye(p)
    before=sum(np.sum(off(C)**2) for C in A)
    for sweep in range(max_sweeps):
        for i in range(p-1):
            for j in range(i+1,p):
                b=A[:,i,j];g=(A[:,j,j]-A[:,i,i])/2
                G=np.array([[b@b,b@g],[b@g,g@g]])
                if np.linalg.norm(G)<1e-25:continue
                _,V=np.linalg.eigh(G);v=V[:,0]
                phi=np.arctan2(v[1],v[0]);theta=phi/2
                theta=(theta+np.pi/4)%(np.pi/2)-np.pi/4
                c,s=np.cos(theta),np.sin(theta)
                J=np.eye(p);J[np.ix_([i,j],[i,j])]=[[c,s],[-s,c]]
                A=J@A@J.T;Q=J@Q
        after=sum(np.sum(off(C)**2) for C in A)
        assert after<=before+1e-10*(1+before),(before,after)
        if before-after<=tol*(1+before):break
        before=after
    return Q,float(after),sweep+1