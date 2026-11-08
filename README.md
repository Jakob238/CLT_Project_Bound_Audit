# Plug-in Classifier Bound Audit

## Project Description
The goal of this project is to test the theoretical excess risk rate for plug in classifiers with different data assumptions. It will also example the effect of boundary slab and Massart noise on classification performance.


## Experiments
Four experiments will be used in ordeer to analyze classification performance.

1. Smooth Margin: Use $X \sim \text{Unif}[0,1]$ and test margin exponents $\alpha \in {1,2}$ with sample sizes $n \in {400,1600,6400}$.
2. Boundary Slab: Set $\eta(x)=1/2$ on $[0.35,0.65]$ and use the $\alpha=1$ rule outside the interval, so 30% of the data has no margin.
3. Massart Halfspace: Use a one dimensional threshold at $1/2$ with labels flipped at a probability of 0.2. Compare the plug-in classifier with threshold ERM.
4. UCI Banknote: Use the Banknote dataset with 1,372 rows and 4 features. Inject Massart flips at a rate of 0.1 and report 0-1 classification error.


## Implementation
Language: Python

Libraries: NumPy, Pandas, Scikit-learn, Matplotlib


## References
[AT07] J.-Y. Audibert and A. B. Tsybakov. Fast learning rates for plug-in classifiers. Ann. Statist. 35(2):608–633, 2007 (arXiv:math/0507180). 

[DKTZ20] I. Diakonikolas, V. Kontonis, C. Tzamos, N. Zarifis. Learning halfspaces with Massart noise under structured distributions. COLT 2020 (PMLR 125). Candidate-list id 129.

## Contributors
Jakob Linenberger

Brayden Garner