import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Every-n"))
"""Class sizes c(s): S2xS2-orbits on tests whose displacement module lies in M_s = {a+a' = 0 mod d/s}, Moebius-inverted over s | d."""
import sys, functools
from verify import family, shifted, PERM, B
def divisors(d): return [s for s in range(1,d+1) if d%s==0]
def mobius(n):
    r=1; p=2
    while n>1:
        if n%p==0:
            n//=p
            if n%p==0: return 0
            r=-r
        p+=1
    return r
@functools.lru_cache(None)
def sizes(d):
    fam=[T for T in family(d)]; assert len(fam)==B(d)
    # third copy label: B_3-A_3 ; T is stored with A_3=0, so the displacement of copy 3 is w[5]
    g=lambda T: functools.reduce(__import__('math').gcd,[w[5] for w in T],d)      # generator of the module of third displacements
    # NOTE: M_T is the row module of displacements of Weyl labels; positions and momenta play the same role, so displacements suffice
    third={T:d//g(T) for T in fam}                                                # largest order of the third label
    def moved(T,sw_in,sw_out):
        return shifted(d,[((w[1],w[0],w[2]) if sw_in else w[:3])+((w[4],w[3],w[5]) if sw_out else w[3:]) for w in T])
    e={}
    for s in divisors(d):
        S={T for T in fam if s%third[T]==0}; left=set(S); cnt=0
        for T in list(S):
            if T in left:
                cnt+=1
                for a in (0,1):
                    for b in (0,1):
                        X=moved(T,a,b); assert X in S; left.discard(X)
        e[s]=cnt
    return {s:sum(mobius(s//t)*e[t] for t in divisors(s)) for s in divisors(d)},e
if __name__=='__main__':
    for d in map(int,sys.argv[1:]): c,e=sizes(d); print(d,'B',B(d),'c(s)',c,flush=True)
