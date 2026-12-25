import numpy as np
import numpy_financial as npf
import matplotlib.pyplot as plt 

CF = [-1600, 1500, 1000, 1500, -2000, -500]
R = 0.04

NPV = npf.npv(R, CF)
print(NPV)

Rs = np.linspace(0, 0.5, 101)
print(Rs)

NPVs = [npf.npv(r, CF) for r in Rs]
print(NPVs)

plt.plot(Rs, NPVs)
plt.xlabel('R')
plt.ylabel('NPV')
plt.savefig('NPVs_Q1.png')
plt.show()

##

face, coupon_rate, T = 1000, 0.0625, 7
t = np.arange(1, T+1)
cf = np.full(T, coupon_rate*face)
cf[-1] += face

# price at R = 0,05
R = 0.05
d = 1/(1+R)**t
P = np.sum(cf*d)

# duration and MD
D = np.sum(t*cf*d)/P
MD = D/(1+R)

# rates move
dR= 0.055 - R
P_approx = P*(1- MD*dR)
P_exact = np.sum(cf/(1+0.055)**t)
print(P, D, MD, P_approx, P_exact)

## exact vs approc for R up to 10%
rates = np.linspace(0, 0.10, 101)
exact = [np.sum(cf / (1 + r) ** t) for r in rates]
approx = P*(1 - MD*(rates-R))

plt.plot(rates, exact, label="Exact price")
plt.plot(rates, approx,"--", label="Duration approx")
plt.axvline(R, color="grey", lw=0.5)
plt.xlabel("Interest rate")
plt.ylabel("Bond price")
plt.legend()
plt.show()
plt.savefig('Sensi.png')

##

n=5 

def facto(n) : 
    
   
    for i in range(1,n): 
        resultat = i * facto(i - 1)
    return(facto(n))
print(facto(3))




                    


