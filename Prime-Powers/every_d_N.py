import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Every-n"))
from threshold import R, B
def Nold(d):
    n=2
    while R(d,n)<330**2*(B(d)-1)**2: n+=1
    return n
