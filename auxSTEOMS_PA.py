# Preamble
import numpy as np

############################################################################################


## Stiff-pump dynamics - unconditional evolution
def solveEOMS_DPA(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [t12, theta12, kappa, Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s","sD","ss","sDsD","sDs"]

    # Define solution vector
    sol = np.zeros( ( int(np.round((tF-t0)/tS))+1,len(qVarName)), dtype=complex )
    
    # Initial condition
    sol[0,:] = y0
    
    # Vector to store noise vectors
    #dwTraj = np.zeros( ( int(np.round((tF-t0)/tS))+1,Nw), dtype=complex )
    
    # Time span vector
    T = np.linspace(t0, tF, int(np.round((tF-t0)/tS))+1 )
    
    # Set time increment
    dt = tS
    
    ############################################################################
    
    # Euler integration
    for n in range(1,len(T)):
        
        # Nw stochastic increments (for conditional evolution only)
#         dW1 = np.random.randn()*np.sqrt(tS)
#         dW2 = np.random.randn()*np.sqrt(tS)
        dW1 = 0    ## only EoMs not stochastic EoMs
        dW2 = 0  
        
        # Store noise trajectory
#         dwTraj[n,0] = dW1
#         dwTraj[n,1] = dW2
            
        # Define unknowns at previous time step
        # Set current variable values using previous solution
        [s,sD,ss,sDsD,sDs] = sol[n-1,:]
        
        # Perform Euler integration step, first-order moments
        sol[n,0:(2*Nop)] = sol[n-1,0:(2*Nop)] + [ dt*(-1j*t12*np.exp(1j*theta12)*sD - kappa/2*s) + np.sqrt(kappa/2)*dW1*(ss-s*s+sDs-sD*s)  + np.sqrt(kappa/2)*dW2*(-1j*ss+1j*s*s+1j*sDs-1j*sD*s), dt*(1j*t12*np.exp(-1j*theta12)*s - kappa/2*sD) + np.sqrt(kappa/2)*dW1*(sDs-sD*s+sDsD-sD*sD)  + np.sqrt(kappa/2)*dW2*(-1j*sDs+1j*sD*s+1j*sDsD-1j*sD*sD)]
                        
         # Perform Euler integration step, second-order moments
        sol[n,(2*Nop):] = sol[n-1,(2*Nop):] + [dt*(-1j*t12*np.exp(1j*theta12) - 1j*t12*np.exp(1j*theta12)*2*sDs - kappa*ss) + np.sqrt(kappa/2)*dW1*(2*ss*s-2*s**3 + 2*sDs*s-2*sD*s**2) + np.sqrt(kappa/2)*dW2*(-1j*2*ss*s+1j*2*s**3 + 1j*2*sDs*s-1j*2*sD*s**2), dt*(1j*t12*np.exp(-1j*theta12) + 1j*t12*np.exp(-1j*theta12)*2*sDs - kappa*sDsD) + np.sqrt(kappa/2)*dW1*(2*sDs*sD-2*sD**2*s + 2*sDsD*sD - 2*sD**3) + np.sqrt(kappa/2)*dW2*(-1j*2*sDs*sD+1j*2*sD**2*s + 1j*2*sDsD*sD - 1j*2*sD**3), dt*(+1j*t12*np.exp(-1j*theta12)*ss - 1j*t12*np.exp(1j*theta12)*sDsD - kappa*sDs) + np.sqrt(kappa/2)*dW1*(sDs*s + ss*sD -2*sD*s**2 + sDs*sD + sDsD*s -2*sD**2*s) + np.sqrt(kappa/2)*dW2*(-1j*(sDs*s + ss*sD -2*sD*s**2) +1j*( sDs*sD + sDsD*s -2*sD**2*s))]
                                               
#                                                dt*(-1j*t12*np.exp(-1j*theta12)*ss + 1j*t12*np.exp(1j*theta12)*sDsD - kappa*sDs) + np.sqrt(kappa/2)*dW1*(sDs*s+ss*sD-2*s**2*sD + sDs*sD + sDsD*s - 2*sD**2*s) +  np.sqrt(kappa/2)*dW2*(-1j*(sDs*s+ss*sD-2*s**2*sD) +1j*( sDs*sD + sDsD*s - 2*sD**2*s))]
    ############################################################################
    
    return sol, T, qVarName

## Stiff-pump dynamics - conditional evolution
def solveSTEOMS_DPA(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [t12, theta12, kappa, Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s","sD","ss","sDsD","sDs"]

    # Define solution vector
    sol = np.zeros( ( int(np.round((tF-t0)/tS))+1,len(qVarName)), dtype=complex )
    
    # Initial condition
    sol[0,:] = y0
    
    # Vector to store noise vectors
    dwTraj = np.zeros( ( int(np.round((tF-t0)/tS))+1,Nw), dtype=complex )
    
    # Time span vector
    T = np.linspace(t0, tF, int(np.round((tF-t0)/tS))+1 )
    
    # Set time increment
    dt = tS
    
    ############################################################################
    
    # Euler integration
    for n in range(1,len(T)):
        
        # Nw stochastic increments (for conditional evolution only)
        dW1 = np.random.randn()*np.sqrt(tS)
        dW2 = np.random.randn()*np.sqrt(tS)
        
        # Store noise trajectory
        dwTraj[n,0] = dW1
        dwTraj[n,1] = dW2
            
        # Define unknowns at previous time step
        # Set current variable values using previous solution
        [s,sD,ss,sDsD,sDs] = sol[n-1,:]
                
        # Perform Euler integration step, first-order moments
        sol[n,0:(2*Nop)] = sol[n-1,0:(2*Nop)] + [ dt*(-1j*t12*np.exp(1j*theta12)*sD - kappa/2*s) + np.sqrt(kappa/2)*dW1*(ss-s*s+sDs-sD*s)  + np.sqrt(kappa/2)*dW2*(-1j*ss+1j*s*s+1j*sDs-1j*sD*s), dt*(1j*t12*np.exp(-1j*theta12)*s - kappa/2*sD) + np.sqrt(kappa/2)*dW1*(sDs-sD*s+sDsD-sD*sD)  + np.sqrt(kappa/2)*dW2*(-1j*sDs+1j*sD*s+1j*sDsD-1j*sD*sD)]
                        
         # Perform Euler integration step, second-order moments
        sol[n,(2*Nop):] = sol[n-1,(2*Nop):] + [dt*(-1j*t12*np.exp(1j*theta12) - 1j*t12*np.exp(1j*theta12)*2*sDs - kappa*ss) + np.sqrt(kappa/2)*dW1*(2*ss*s-2*s**3 + 2*sDs*s-2*sD*s**2) + np.sqrt(kappa/2)*dW2*(-1j*2*ss*s+1j*2*s**3 + 1j*2*sDs*s-1j*2*sD*s**2), dt*(1j*t12*np.exp(-1j*theta12) + 1j*t12*np.exp(-1j*theta12)*2*sDs - kappa*sDsD) + np.sqrt(kappa/2)*dW1*(2*sDs*sD-2*sD**2*s + 2*sDsD*sD - 2*sD**3) + np.sqrt(kappa/2)*dW2*(-1j*2*sDs*sD+1j*2*sD**2*s + 1j*2*sDsD*sD - 1j*2*sD**3), dt*(+1j*t12*np.exp(-1j*theta12)*ss - 1j*t12*np.exp(1j*theta12)*sDsD - kappa*sDs) + np.sqrt(kappa/2)*dW1*(sDs*s + ss*sD -2*sD*s**2 + sDs*sD + sDsD*s -2*sD**2*s) + np.sqrt(kappa/2)*dW2*(-1j*(sDs*s + ss*sD -2*sD*s**2) +1j*( sDs*sD + sDsD*s -2*sD**2*s))]
        
#                                                dt*(-1j*t12*np.exp(-1j*theta12)*ss + 1j*t12*np.exp(1j*theta12)*sDsD - kappa*sDs) + np.sqrt(kappa/2)*dW1*(sDs*s+ss*sD-2*s**2*sD + sDs*sD + sDsD*s - 2*sD**2*s) +  np.sqrt(kappa/2)*dW2*(-1j*(sDs*s+ss*sD-2*s**2*sD) +1j*( sDs*sD + sDsD*s - 2*sD**2*s))]
    ############################################################################
    
    return sol, T, qVarName, dwTraj


