from pathlib import Path
import csv, hashlib, subprocess, sys
import numpy as np
root=Path(__file__).resolve().parent
src=root
def read(name):
    return np.loadtxt(src/name,delimiter=',',skiprows=1)
def check_matrix():
    rng=np.random.default_rng(42)
    for n in (4,8,16,32,64):
        a,b=rng.random((2,n,n))
        e=abs(a@b-np.einsum('ik,kj->ij',a,b,optimize=False)).sum()
        assert e<1e-6
        print('Matrix n, total and mean absolute discrepancy',n,e,e/n**2)
    R=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    F=np.array([[1,0,3,0],[0,2,4,0],[0,0,0,1]])
    assert np.array_equal(R@F,np.array([[0,-2,-4,0],[1,0,3,0],[0,0,0,1]]))
    assert np.allclose(np.linalg.norm(F,axis=0),np.linalg.norm(R@F,axis=0))

if __name__=='__main__':
    check_matrix()
