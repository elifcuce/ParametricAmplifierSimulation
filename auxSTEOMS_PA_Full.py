# Preamble
import numpy as np
import scipy as sp

############################################################################################


#Solve for steady-state stable solutions in classical limit for parametric amplifier with Kerr
def solveKerrPump(parameters):

    [omegaS2, g32, kappa2, epsP2, phiP2, etaD2, phiD2, g4, Nop, Nw] = parameters

    DeltaP = 24*g4+omegaS2
    etaP2 = np.sqrt(kappa2)*epsP2*np.exp(-1j*phiP2)
    polynCoeff = [144*g4**2, -24*g4*DeltaP,((kappa2/2)**2+DeltaP**2), -(np.abs(etaP2))**2]

    pSqRoots = np.roots(polynCoeff)

    # return pSqRoots

    pSqPosRoot = []

    for i in range(0,len(pSqRoots)):
        if np.imag(pSqRoots[i]) == 0:
            if np.real(pSqRoots[i]) > 0:
                pSqPosRoot = np.append(pSqPosRoot,np.real(pSqRoots[i]))


    
    if len(pSqPosRoot)==1:
        
        pRIMat = np.array([[-kappa2/2, -DeltaP+12*g4*pSqPosRoot[0]],[DeltaP-12*g4*pSqPosRoot[0],-kappa2/2]])
        etaMat = np.array([-np.imag(etaP2),np.real(etaP2)])
        [PReal,PImag] = np.matmul(sp.linalg.inv(pRIMat),etaMat)
        Pss = PReal + 1j*PImag
        return Pss, pSqPosRoot
        
    else:
        return pSqPosRoot


                
            
        

## Full parametric amplifier dynamics - including non-stiff pump effects - dynamics in classical limit
def solveEOMS_DPA_Full_Cl(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [omegaS2, g32, kappa2, epsP2, phiP2, etaD2, phiD2, g4, Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s2","p2"]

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
        
        dW1 = 0    ## only EoMs not stochastic EoMs
        dW2 = 0  
        
        # Define unknowns at previous time step
        # Set current variable values using previous solution
        [s2,p2] = sol[n-1,:]
        
        # Perform Euler integration step, first-order moments
        sol[n,:] = sol[n-1,:] + [dt*(s2*(-kappa2/2-1j*24*g4)-1j*6*g32*np.conj(s2)*p2 - 1j*12*g4*(np.abs(s2)**2)*s2 - 1j*24*g4*(np.abs(p2)**2)*s2 + 
          1j*etaD2*np.sqrt(kappa2)*(- np.cos(phiD2) + 1j* np.sin(phiD2))), dt*(p2*(-kappa2/2+1j*(24*g4+omegaS2)) -1j*g32*s2*s2 -1j*12*g4*(np.abs(p2)**2)*p2 -      1j*24*g4*(np.abs(s2)**2)*p2 + 1j*epsP2* np.sqrt(kappa2)*(- np.cos(phiP2) + 1j* np.sin(phiP2)))]

    # -0.5*(dt*kappa2*s2) + 
    #    dt*1j*(-24*g4*s2 - 
    #       24*g4*(Cp2Ds2*p2 + Cs2p2*p2D + 
    #          (Cp2Dp2 + p2*p2D)*s2) - 6*g32*(Cs2Dp2 + p2*s2D) - 
    #       12*g4*(2*Cs2Ds2*s2 + (Cs2s2 + s2**2)*s2D) + 
    #       etaD2* np.sqrt(kappa2)*(- np.cos(phiD2) + 1j* np.sin(phiD2))),
    #   -0.5*(dt*kappa2*p2) + 
    #    dt*1j*((24*g4 + omegaS2)*p2 - 
    #       12*g4*(2*Cp2Dp2*p2 + (Cp2p2 + p2**2)*p2D) - 
    #       3*g32*(Cs2s2 + s2**2) - 
    #       24*g4*(Cs2Ds2*p2 + Cs2Dp2*s2 + (Cs2p2 + p2*s2)*s2D) + 
    #       epsP2* np.sqrt(kappa2)*(- np.cos(phiP2) + 1j* np.sin(phiP2)))
                                               
    ############################################################################
    
    return sol, T, qVarName


## Parametric amplifier dynamics - stiff pump - dynamics in classical limit
def solveEOMS_DPA_Stiff_Cl(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [Delta2, g2, phi2, Lambda, kappa2, etaD2, phiD2 , Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s2"]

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
        
        dW1 = 0    ## only EoMs not stochastic EoMs
        dW2 = 0  
        
        # Define unknowns at previous time step
        # Set current variable values using previous solution
        [s2] = sol[n-1,:]
        
        # Perform Euler integration step, first-order moments
        sol[n,:] = sol[n-1,:] + [dt*((1j*Delta2-kappa2/2)*s2 -1j*g2*np.exp(1j*phi2)*np.conj(s2)+1j*Lambda*(np.abs(s2)**2)*s2 - 
          etaD2*np.sqrt(kappa2)*(np.cos(phiD2) + 1j*np.sin(phiD2)))]
        
       #  -0.5*(dt*kappa2*s2) + 
       # dt*(Delta2*1j*s2 + 
       #    1j*Lambda*(2*Cs2Ds2*s2 + (Cs2s2 + s2**2)*s2D) - 
       #    g2*1j*s2D*(np.cos(phi2) + 1j*np.sin(phi2)) - 
       #    etaD2*np.sqrt(kappa2)*(np.cos(phiD2) + 1j*np.sin(phiD2)))
                                               
    ############################################################################
    
    return sol, T, qVarName



## Full parametric amplifier dynamics - including non-stiff pump effects - unconditional evolution
def solveEOMS_DPA_Full(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [omegaS2, g32, kappa2, epsP2, phiP2, etaD2, phiD2, g4, Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s2","p2","s2D","p2D","Cs2s2","Cs2p2","Cp2p2",
      "Cs2Ds2","Cs2Dp2","Cp2Ds2","Cp2Dp2","Cs2Ds2D","Cs2Dp2D",
      "Cp2Dp2D"]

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
        [s2,p2,s2D,p2D,Cs2s2,Cs2p2,Cp2p2,Cs2Ds2,Cs2Dp2,Cp2Ds2,
      Cp2Dp2,Cs2Ds2D,Cs2Dp2D,Cp2Dp2D] = sol[n-1,:]
        
        # Perform Euler integration step, first-order moments
        sol[n,0:(2*Nop)] = sol[n-1,0:(2*Nop)] + [-0.5*(dt*kappa2*s2) + 
       dt*1j*(-24*g4*s2 - 
          24*g4*(Cp2Ds2*p2 + Cs2p2*p2D + 
             (Cp2Dp2 + p2*p2D)*s2) - 6*g32*(Cs2Dp2 + p2*s2D) - 
          12*g4*(2*Cs2Ds2*s2 + (Cs2s2 + s2**2)*s2D) + 
          etaD2* np.sqrt(kappa2)*(- np.cos(phiD2) + 1j* np.sin(phiD2))),
      -0.5*(dt*kappa2*p2) + 
       dt*1j*((24*g4 + omegaS2)*p2 - 
          12*g4*(2*Cp2Dp2*p2 + (Cp2p2 + p2**2)*p2D) - 
          3*g32*(Cs2s2 + s2**2) - 
          24*g4*(Cs2Ds2*p2 + Cs2Dp2*s2 + (Cs2p2 + p2*s2)*s2D) + 
          epsP2* np.sqrt(kappa2)*(- np.cos(phiP2) + 1j* np.sin(phiP2))),
      -0.5*(dt*kappa2*s2D) + 
       dt*1j*(6*g32*(Cp2Ds2 + p2D*s2) + 24*g4*s2D + 
          24*g4*(Cs2Dp2D*p2 + Cs2Dp2*p2D + 
             (Cp2Dp2 + p2*p2D)*s2D) + 
          12*g4*(Cs2Ds2D*s2 + s2D*(2*Cs2Ds2 + s2*s2D)) + 
          etaD2* np.sqrt(kappa2)*( np.cos(phiD2) + 1j* np.sin(phiD2))),
      -0.5*(dt*kappa2*p2D) + 
       dt*1j*(-((24*g4 + omegaS2)*p2D) + 
          12*g4*(Cp2Dp2D*p2 + p2D*(2*Cp2Dp2 + p2*p2D)) + 
          24*g4*(Cs2Ds2*p2D + Cs2Dp2D*s2 + 
             (Cp2Ds2 + p2D*s2)*s2D) + 
          3*g32*(Cs2Ds2D + s2D**2) + 
          epsP2* np.sqrt(kappa2)*( np.cos(phiP2) + 1j* np.sin(phiP2))) ]
                        
         # Perform Euler integration step, second-order moments
        sol[n,(2*Nop):] = sol[n-1,(2*Nop):] + [-(dt*(6*1j*(2*g4*s2*
               (4*Cs2p2*p2D + s2 + 2*Cs2Ds2*s2) + 
              8*Cp2Ds2*g4*(2*Cs2p2 + p2*s2) + 
              g32*(p2 + 2*Cs2Ds2*p2 + 2*Cs2p2*s2D)) + 
           Cs2s2*(kappa2 + 
              12*g4*1j*(5 + 4*Cp2Dp2 + 6*Cs2Ds2 + 4*p2*p2D + 
                 4*s2*s2D)))),
      -(dt*(6*1j*(6*Cs2Dp2*Cs2s2*g4 + Cs2Dp2*g32*p2 + 
              2*Cp2Ds2*g4*(3*Cp2p2 + p2**2) + Cs2s2*g32*s2 + 
              4*g4*p2*s2 + 4*Cp2Dp2*g4*p2*s2 + 
              4*Cs2Ds2*g4*p2*s2 + 4*Cp2p2*g4*p2D*s2 + 
              2*Cs2Dp2*g4*s2**2 + Cp2p2*g32*s2D + 
              4*Cs2s2*g4*p2*s2D) + 
           Cs2p2*(kappa2 - 1j*omegaS2 + 
              24*g4*1j*(1 + 3*Cp2Dp2 + 3*Cs2Ds2 + 2*p2*p2D + 
                 2*s2*s2D)))),
      -(dt*(12*1j*(Cs2p2*g32*s2 + 
              4*Cs2Dp2*g4*(2*Cs2p2 + p2*s2) + 
              g4*p2*(p2 + 2*Cp2Dp2*p2 + 4*Cs2p2*s2D)) + 
           Cp2p2*(kappa2 - 2*1j*omegaS2 + 
              12*g4*1j*(-3 + 6*Cp2Dp2 + 4*Cs2Ds2 + 4*p2*p2D + 
                 4*s2*s2D)))),
      -(dt*(Cs2Ds2*kappa2 + 
           6*1j*(Cs2Ds2D*g32*p2 - Cs2s2*g32*p2D - 
              Cp2Ds2*g32*s2 + 4*Cs2Dp2D*g4*p2*s2 + 
              4*Cs2Dp2*g4*p2D*s2 + 2*Cs2Ds2D*g4*s2**2 + 
              Cs2Dp2*g32*s2D - 4*Cp2Ds2*g4*p2*s2D - 
              4*Cs2p2*g4*p2D*s2D - 2*Cs2s2*g4*s2D**2))),
      dt*(Cs2Dp2*(-kappa2 + 
            1j*(24*(2 + Cp2Dp2 - Cs2Ds2)*g4 + omegaS2)) + 
         6*1j*(-2*Cs2Dp2D*g4*p2**2 + Cs2p2*g32*p2D + 
            Cp2Dp2*g32*s2 - Cs2Ds2*g32*s2 - 
            2*Cs2Ds2D*g4*(Cs2p2 + 2*p2*s2) + 
            4*Cp2Dp2*g4*p2*s2D - 4*Cs2Ds2*g4*p2*s2D + 
            2*Cs2p2*g4*s2D**2 + 2*Cp2p2*g4*(Cs2Dp2D + 2*p2D*s2D)
            )),-(dt*(Cp2Ds2*
            (kappa2 + 1j*
               (24*(2 + Cp2Dp2 - Cs2Ds2)*g4 + omegaS2)) + 
           6*1j*(-2*Cs2Dp2D*Cs2s2*g4 + Cs2Dp2D*g32*p2 - 
              2*Cs2p2*g4*p2D**2 + 4*Cp2Dp2*g4*p2D*s2 - 
              4*Cs2Ds2*g4*p2D*s2 + 2*Cs2Dp2D*g4*s2**2 + 
              2*Cp2Dp2D*g4*(Cs2p2 + 2*p2*s2) + Cp2Dp2*g32*s2D - 
              Cs2Ds2*g32*s2D - 4*Cs2s2*g4*p2D*s2D))),
      -(dt*(Cp2Dp2*kappa2 + 
           6*1j*(2*Cp2Dp2D*g4*p2**2 - 2*Cp2p2*g4*p2D**2 + 
              Cp2Ds2*g32*s2 + 4*Cs2Dp2D*g4*p2*s2 - 
              4*Cs2Dp2*g4*p2D*s2 - Cs2Dp2*g32*s2D + 
              4*Cp2Ds2*g4*p2*s2D - 4*Cs2p2*g4*p2D*s2D))),
      dt*(6*1j*(g32*(p2D + 2*Cs2Ds2*p2D + 2*Cs2Dp2D*s2) + 
            2*g4*s2D*(4*Cs2Dp2D*p2 + s2D + 2*Cs2Ds2*s2D) + 
            8*Cs2Dp2*g4*(2*Cs2Dp2D + p2D*s2D)) + 
         Cs2Ds2D*(-kappa2 + 
            12*g4*1j*(5 + 4*Cp2Dp2 + 6*Cs2Ds2 + 4*p2*p2D + 
               4*s2*s2D))),
      dt*(6*1j*(6*Cp2Ds2*Cs2Ds2D*g4 + Cp2Ds2*g32*p2D + 
            2*Cs2Dp2*g4*p2D**2 + 4*Cs2Ds2D*g4*p2D*s2 + 
            Cs2Ds2D*g32*s2D + 4*g4*p2D*s2D + 
            4*Cp2Dp2*g4*p2D*s2D + 4*Cs2Ds2*g4*p2D*s2D + 
            2*Cp2Ds2*g4*s2D**2 + 
            Cp2Dp2D*(6*Cs2Dp2*g4 + g32*s2 + 4*g4*p2*s2D)) + 
         Cs2Dp2D*(-kappa2 - 1j*omegaS2 + 
            24*g4*1j*(1 + 3*Cp2Dp2 + 3*Cs2Ds2 + 2*p2*p2D + 
               2*s2*s2D))),
      dt*(12*1j*(g4*p2D*(p2D + 2*Cp2Dp2*p2D + 4*Cs2Dp2D*s2) + 
            Cs2Dp2D*g32*s2D + 4*Cp2Ds2*g4*(2*Cs2Dp2D + p2D*s2D))
           + Cp2Dp2D*(-kappa2 - 2*1j*omegaS2 + 
            12*g4*1j*(-3 + 6*Cp2Dp2 + 4*Cs2Ds2 + 4*p2*p2D + 
               4*s2*s2D)))]
                                               
    ############################################################################
    
    return sol, T, qVarName

## Full parametric amplifier dynamics - including non-stiff pump effects - conditional evolution
def solveSTEOMS_DPA_Full(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [omegaS2, g32, kappa2, epsP2, phiP2, etaD2, phiD2, g4, Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s2","p2","s2D","p2D","Cs2s2","Cs2p2","Cp2p2",
      "Cs2Ds2","Cs2Dp2","Cp2Ds2","Cp2Dp2","Cs2Ds2D","Cs2Dp2D",
      "Cp2Dp2D"]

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
        [s2,p2,s2D,p2D,Cs2s2,Cs2p2,Cp2p2,Cs2Ds2,Cs2Dp2,Cp2Ds2,
      Cp2Dp2,Cs2Ds2D,Cs2Dp2D,Cp2Dp2D] = sol[n-1,:]
                
        # Perform Euler integration step, first-order moments
        sol[n,0:(2*Nop)] = sol[n-1,0:(2*Nop)] + [((Cs2Ds2 + Cs2s2)*dW1* np.sqrt(kappa2))/ np.sqrt(2) + 
       ((Cs2Ds2 - Cs2s2)*dW2* np.sqrt(kappa2)*1j)/ np.sqrt(2) - 
       (dt*kappa2*s2)/2. + 
       dt*1j*(-24*g4*s2 - 
          24*g4*(Cp2Ds2*p2 + Cs2p2*p2D + 
             (Cp2Dp2 + p2*p2D)*s2) - 6*g32*(Cs2Dp2 + p2*s2D) - 
          12*g4*(2*Cs2Ds2*s2 + (Cs2s2 + s2**2)*s2D) + 
          etaD2* np.sqrt(kappa2)*(- np.cos(phiD2) + 1j* np.sin(phiD2))),
      ((Cs2Dp2 + Cs2p2)*dW1* np.sqrt(kappa2))/ np.sqrt(2) + 
       ((Cs2Dp2 - Cs2p2)*dW2* np.sqrt(kappa2)*1j)/ np.sqrt(2) - 
       (dt*kappa2*p2)/2. + 
       dt*1j*((24*g4 + omegaS2)*p2 - 
          12*g4*(2*Cp2Dp2*p2 + (Cp2p2 + p2**2)*p2D) - 
          3*g32*(Cs2s2 + s2**2) - 
          24*g4*(Cs2Ds2*p2 + Cs2Dp2*s2 + (Cs2p2 + p2*s2)*s2D) + 
          epsP2* np.sqrt(kappa2)*(- np.cos(phiP2) + 1j* np.sin(phiP2))),
      ((Cs2Ds2 + Cs2Ds2D)*dW1* np.sqrt(kappa2))/ np.sqrt(2) - 
       ((Cs2Ds2 - Cs2Ds2D)*dW2* np.sqrt(kappa2)*1j)/ np.sqrt(2) - 
       (dt*kappa2*s2D)/2. + 
       dt*1j*(6*g32*(Cp2Ds2 + p2D*s2) + 24*g4*s2D + 
          24*g4*(Cs2Dp2D*p2 + Cs2Dp2*p2D + 
             (Cp2Dp2 + p2*p2D)*s2D) + 
          12*g4*(Cs2Ds2D*s2 + s2D*(2*Cs2Ds2 + s2*s2D)) + 
          etaD2* np.sqrt(kappa2)*( np.cos(phiD2) + 1j* np.sin(phiD2))),
      ((Cp2Ds2 + Cs2Dp2D)*dW1* np.sqrt(kappa2))/ np.sqrt(2) - 
       ((Cp2Ds2 - Cs2Dp2D)*dW2* np.sqrt(kappa2)*1j)/ np.sqrt(2) - 
       (dt*kappa2*p2D)/2. + 
       dt*1j*(-((24*g4 + omegaS2)*p2D) + 
          12*g4*(Cp2Dp2D*p2 + p2D*(2*Cp2Dp2 + p2*p2D)) + 
          24*g4*(Cs2Ds2*p2D + Cs2Dp2D*s2 + 
             (Cp2Ds2 + p2D*s2)*s2D) + 
          3*g32*(Cs2Ds2D + s2D**2) + 
          epsP2* np.sqrt(kappa2)*( np.cos(phiP2) + 1j* np.sin(phiP2)))]
                        
         # Perform Euler integration step, second-order moments
        sol[n,(2*Nop):] = sol[n-1,(2*Nop):] + [-0.5*(dt*(Cs2Ds2**2*kappa2*(1 + 1j**2) + 
           Cs2s2**2*kappa2*(1 + 1j**2) + 
           Cs2Ds2*(2*Cs2s2*(kappa2 + 72*g4*1j - kappa2*1j**2) + 
              24*1j*(g32*p2 + 2*g4*s2**2)) + 
           12*1j*(2*g4*s2*(4*Cs2p2*p2D + s2) + 
              8*Cp2Ds2*g4*(2*Cs2p2 + p2*s2) + 
              g32*(p2 + 2*Cs2p2*s2D)) + 
           2*Cs2s2*(kappa2 + 
              12*g4*1j*(5 + 4*Cp2Dp2 + 4*p2*p2D + 4*s2*s2D)))),
      -0.5*(dt*(Cs2Dp2*(Cs2Ds2*kappa2*(1 + 1j**2) + 
              Cs2s2*(kappa2 + 72*g4*1j - kappa2*1j**2) + 
              12*1j*(g32*p2 + 2*g4*s2**2)) + 
           12*1j*(2*Cp2Ds2*g4*(3*Cp2p2 + p2**2) + 
              Cs2s2*g32*s2 + 4*g4*p2*s2 + 4*Cp2Dp2*g4*p2*s2 + 
              4*Cs2Ds2*g4*p2*s2 + 4*Cp2p2*g4*p2D*s2 + 
              Cp2p2*g32*s2D + 4*Cs2s2*g4*p2*s2D) + 
           Cs2p2*(kappa2*
               (2 + Cs2Ds2 + Cs2s2 - Cs2Ds2*1j**2 + Cs2s2*1j**2)
                - 2*1j*omegaS2 + 
              48*g4*1j*(1 + 3*Cp2Dp2 + 3*Cs2Ds2 + 2*p2*p2D + 
                 2*s2*s2D)))),
      -0.5*(dt*(Cs2p2**2*kappa2 + Cs2p2**2*kappa2*1j**2 + 
           Cs2Dp2**2*kappa2*(1 + 1j**2) + 
           2*Cs2Dp2*Cs2p2*(kappa2 + 96*g4*1j - kappa2*1j**2) + 
           24*g4*1j*p2**2 + 48*Cp2Dp2*g4*1j*p2**2 + 
           24*Cs2p2*g32*1j*s2 + 96*Cs2Dp2*g4*1j*p2*s2 + 
           96*Cs2p2*g4*1j*p2*s2D + 
           2*Cp2p2*(kappa2 - 2*1j*omegaS2 + 
              12*g4*1j*(-3 + 6*Cp2Dp2 + 4*Cs2Ds2 + 4*p2*p2D + 
                 4*s2*s2D)))),
      (dt*(Cs2Ds2**2*kappa2*(-1 + 1j**2) + 
           Cs2Ds2D*Cs2s2*kappa2*(-1 + 1j**2) - 
           Cs2Ds2*kappa2*
            (2 + Cs2Ds2D + Cs2s2 + Cs2Ds2D*1j**2 + Cs2s2*1j**2)\
            - 12*Cs2Ds2D*1j*(g32*p2 + 2*g4*s2**2) + 
           12*1j*(Cs2s2*g32*p2D + Cp2Ds2*g32*s2 - 
              4*Cs2Dp2D*g4*p2*s2 - 4*Cs2Dp2*g4*p2D*s2 - 
              Cs2Dp2*g32*s2D + 4*Cp2Ds2*g4*p2*s2D + 
              4*Cs2p2*g4*p2D*s2D + 2*Cs2s2*g4*s2D**2)))/2.,
      (dt*(-(Cs2Ds2D*Cs2p2*kappa2) + 24*Cp2p2*Cs2Dp2D*g4*1j - 
           24*Cs2Ds2D*Cs2p2*g4*1j + 
           Cs2Ds2D*Cs2p2*kappa2*1j**2 - 
           Cs2Ds2*Cs2p2*kappa2*(1 + 1j**2) - 
           Cs2Dp2*kappa2*
            (2 + Cs2Ds2 + Cs2Ds2D - Cs2Ds2*1j**2 + 
              Cs2Ds2D*1j**2) + 
           2*Cs2Dp2*1j*(24*(2 + Cp2Dp2 - Cs2Ds2)*g4 + 
              omegaS2) - 24*Cs2Dp2D*g4*1j*p2**2 + 
           12*Cs2p2*g32*1j*p2D + 12*Cp2Dp2*g32*1j*s2 - 
           48*Cs2Ds2D*g4*1j*p2*s2 + 48*Cp2Dp2*g4*1j*p2*s2D + 
           48*Cp2p2*g4*1j*p2D*s2D + 24*Cs2p2*g4*1j*s2D**2 - 
           12*Cs2Ds2*1j*(g32*s2 + 4*g4*p2*s2D)))/2.,
      (dt*(Cp2Ds2*(-(kappa2*
                 (2 + Cs2Ds2 + Cs2s2 - Cs2Ds2*1j**2 + 
                   Cs2s2*1j**2)) - 
              2*1j*(24*(2 + Cp2Dp2 - Cs2Ds2)*g4 + omegaS2)) - 
           Cs2Dp2D*(Cs2Ds2*kappa2*(1 + 1j**2) + 
              Cs2s2*(kappa2 - 24*g4*1j - kappa2*1j**2) + 
              12*1j*(g32*p2 + 2*g4*s2**2)) + 
           12*1j*(2*Cs2p2*g4*p2D**2 - 4*Cp2Dp2*g4*p2D*s2 + 
              4*Cs2Ds2*g4*p2D*s2 - 
              2*Cp2Dp2D*g4*(Cs2p2 + 2*p2*s2) - Cp2Dp2*g32*s2D + 
              Cs2Ds2*g32*s2D + 4*Cs2s2*g4*p2D*s2D)))/2.,
      -0.5*(dt*(2*Cp2Dp2*kappa2 + Cs2Dp2*Cs2Dp2D*kappa2 + 
           Cs2Dp2D*Cs2p2*kappa2 + Cs2Dp2*Cs2Dp2D*kappa2*1j**2 - 
           Cs2Dp2D*Cs2p2*kappa2*1j**2 + 
           24*Cp2Dp2D*g4*1j*p2**2 - 24*Cp2p2*g4*1j*p2D**2 + 
           48*Cs2Dp2D*g4*1j*p2*s2 - 48*Cs2Dp2*g4*1j*p2D*s2 - 
           12*Cs2Dp2*g32*1j*s2D - 48*Cs2p2*g4*1j*p2D*s2D + 
           Cp2Ds2*(Cs2p2*kappa2*(1 + 1j**2) + 
              Cs2Dp2*(kappa2 - kappa2*1j**2) + 
              12*1j*(g32*s2 + 4*g4*p2*s2D)))),
      -0.5*(dt*(Cs2Ds2**2*kappa2*(1 + 1j**2) + 
           Cs2Ds2D**2*kappa2*(1 + 1j**2) - 
           12*1j*(g32*(p2D + 2*Cs2Dp2D*s2) + 
              2*g4*s2D*(4*Cs2Dp2D*p2 + s2D) + 
              8*Cs2Dp2*g4*(2*Cs2Dp2D + p2D*s2D)) + 
           2*Cs2Ds2D*(kappa2 - 
              12*g4*1j*(5 + 4*Cp2Dp2 + 4*p2*p2D + 4*s2*s2D)) - 
           2*Cs2Ds2*(72*Cs2Ds2D*g4*1j + 
              Cs2Ds2D*kappa2*(-1 + 1j**2) + 
              12*1j*(g32*p2D + 2*g4*s2D**2)))),
      (dt*(12*1j*(2*Cs2Dp2*g4*p2D**2 + 4*Cs2Ds2D*g4*p2D*s2 + 
              Cs2Ds2D*g32*s2D + 4*g4*p2D*s2D + 
              4*Cp2Dp2*g4*p2D*s2D + 4*Cs2Ds2*g4*p2D*s2D + 
              Cp2Dp2D*(6*Cs2Dp2*g4 + g32*s2 + 4*g4*p2*s2D)) + 
           Cs2Dp2D*(-(kappa2*
                 (2 + Cs2Ds2 + Cs2Ds2D - Cs2Ds2*1j**2 + 
                   Cs2Ds2D*1j**2)) - 2*1j*omegaS2 + 
              48*g4*1j*(1 + 3*Cp2Dp2 + 3*Cs2Ds2 + 2*p2*p2D + 
                 2*s2*s2D)) + 
           Cp2Ds2*(72*Cs2Ds2D*g4*1j + 
              Cs2Ds2D*kappa2*(-1 + 1j**2) - 
              Cs2Ds2*kappa2*(1 + 1j**2) + 
              12*1j*(g32*p2D + 2*g4*s2D**2))))/2.,
      -0.5*(dt*(Cs2Dp2D**2*kappa2 + Cs2Dp2D**2*kappa2*1j**2 + 
           Cp2Ds2**2*kappa2*(1 + 1j**2) - 24*g4*1j*p2D**2 - 
           48*Cp2Dp2*g4*1j*p2D**2 - 96*Cs2Dp2D*g4*1j*p2D*s2 - 
           24*Cs2Dp2D*g32*1j*s2D - 
           2*Cp2Ds2*(96*Cs2Dp2D*g4*1j + 
              Cs2Dp2D*kappa2*(-1 + 1j**2) + 48*g4*1j*p2D*s2D) + 
           2*Cp2Dp2D*(kappa2 + 
              2*1j*(omegaS2 - 
                 6*g4*(-3 + 6*Cp2Dp2 + 4*Cs2Ds2 + 4*p2*p2D + 
                    4*s2*s2D)))))]
        
    ############################################################################
    
    return sol, T, qVarName, dwTraj

## Stiff-pump dynamics - conditional evolution
def solveSTEOMS_DPA_Stiff(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [Delta2, g2, phi2, Lambda, kappa2, etaD2, phiD2 , Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s2","s2D","Cs2s2","Cs2Ds2","Cs2Ds2D"]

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
        [s2,s2D,Cs2s2,Cs2Ds2,Cs2Ds2D] = sol[n-1,:]
                
        # Perform Euler integration step, first-order moments
        sol[n,0:(2*Nop)] = sol[n-1,0:(2*Nop)] + [((Cs2Ds2 + Cs2s2)*dW1* np.sqrt(kappa2))/ np.sqrt(2) + 
       ((Cs2Ds2 - Cs2s2)*dW2* np.sqrt(kappa2)*1j)/ np.sqrt(2) - 
       (dt*kappa2*s2)/2. + 
       dt*(Delta2*1j*s2 + 
          1j*Lambda*(2*Cs2Ds2*s2 + (Cs2s2 + s2**2)*s2D) - 
          g2*1j*s2D*( np.cos(phi2) + 1j* np.sin(phi2)) - 
          etaD2* np.sqrt(kappa2)*( np.cos(phiD2) + 1j* np.sin(phiD2))),
      ((Cs2Ds2 + Cs2Ds2D)*dW1* np.sqrt(kappa2))/ np.sqrt(2) - 
       ((Cs2Ds2 - Cs2Ds2D)*dW2* np.sqrt(kappa2)*1j)/ np.sqrt(2) - 
       (dt*kappa2*s2D)/2. - 
       dt*(-(g2*1j*s2* np.cos(phi2)) + 
          etaD2* np.sqrt(kappa2)* np.cos(phiD2) + 
          1j*(Cs2Ds2D*Lambda*s2 + Delta2*s2D + 
             2*Cs2Ds2*Lambda*s2D + Lambda*s2*s2D**2 + 
             g2*1j*s2* np.sin(phi2) - etaD2* np.sqrt(kappa2)* np.sin(phiD2)))]
                        
         # Perform Euler integration step, second-order moments
        sol[n,(2*Nop):] = sol[n-1,(2*Nop):] + [-0.5*(dt*(Cs2Ds2**2*kappa2 + 2*Cs2s2*kappa2 + 
           2*Cs2Ds2*Cs2s2*kappa2 + Cs2s2**2*kappa2 - 
           4*Cs2s2*Delta2*1j + Cs2Ds2**2*kappa2*1j**2 - 
           2*Cs2Ds2*Cs2s2*kappa2*1j**2 + Cs2s2**2*kappa2*1j**2 - 
           2*Cs2s2*1j*Lambda - 12*Cs2Ds2*Cs2s2*1j*Lambda - 
           2*1j*Lambda*s2**2 - 4*Cs2Ds2*1j*Lambda*s2**2 - 
           8*Cs2s2*1j*Lambda*s2*s2D + 
           2*(1 + 2*Cs2Ds2)*g2*1j* np.cos(phi2) + 
           2*(1 + 2*Cs2Ds2)*g2*1j**2* np.sin(phi2))),
      (dt*(-2*Cs2Ds2*kappa2 - Cs2Ds2**2*kappa2 - 
           Cs2Ds2*Cs2Ds2D*kappa2 - Cs2Ds2*Cs2s2*kappa2 - 
           Cs2Ds2D*Cs2s2*kappa2 + Cs2Ds2**2*kappa2*1j**2 - 
           Cs2Ds2*Cs2Ds2D*kappa2*1j**2 - 
           Cs2Ds2*Cs2s2*kappa2*1j**2 + 
           Cs2Ds2D*Cs2s2*kappa2*1j**2 + 
           2*Cs2Ds2D*1j*Lambda*s2**2 - 
           2*Cs2s2*1j*Lambda*s2D**2 - 
           2*(Cs2Ds2D - Cs2s2)*g2*1j* np.cos(phi2) - 
           2*(Cs2Ds2D + Cs2s2)*g2*1j**2* np.sin(phi2)))/2.,
      -0.5*(dt*(Cs2Ds2**2*kappa2 + 2*Cs2Ds2D*kappa2 + 
           2*Cs2Ds2*Cs2Ds2D*kappa2 + Cs2Ds2D**2*kappa2 + 
           4*Cs2Ds2D*Delta2*1j + Cs2Ds2**2*kappa2*1j**2 - 
           2*Cs2Ds2*Cs2Ds2D*kappa2*1j**2 + 
           Cs2Ds2D**2*kappa2*1j**2 + 2*Cs2Ds2D*1j*Lambda + 
           12*Cs2Ds2*Cs2Ds2D*1j*Lambda + 
           8*Cs2Ds2D*1j*Lambda*s2*s2D + 2*1j*Lambda*s2D**2 + 
           4*Cs2Ds2*1j*Lambda*s2D**2 - 
           2*(1 + 2*Cs2Ds2)*g2*1j* np.cos(phi2) + 
           2*(1 + 2*Cs2Ds2)*g2*1j**2* np.sin(phi2)))]
        
    ############################################################################
    
    return sol, T, qVarName, dwTraj



## Stiff-pump dynamics - unconditional evolution
def solveEOMS_DPA_Stiff(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [Delta2, g2, phi2, Lambda, kappa2, etaD2, phiD2 , Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s2","s2D","Cs2s2","Cs2Ds2","Cs2Ds2D"]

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
        [s2,s2D,Cs2s2,Cs2Ds2,Cs2Ds2D] = sol[n-1,:]
        
        # Perform Euler integration step, first-order moments
        sol[n,0:(2*Nop)] = sol[n-1,0:(2*Nop)] + [-0.5*(dt*kappa2*s2) + 
       dt*(Delta2*1j*s2 + 
          1j*Lambda*(2*Cs2Ds2*s2 + (Cs2s2 + s2**2)*s2D) - 
          g2*1j*s2D*(np.cos(phi2) + 1j*np.sin(phi2)) - 
          etaD2*np.sqrt(kappa2)*(np.cos(phiD2) + 1j*np.sin(phiD2))),
      -0.5*(dt*(2*Cs2Ds2D*1j*Lambda*s2 + kappa2*s2D + 
           2*Delta2*1j*s2D + 4*Cs2Ds2*1j*Lambda*s2D + 
           2*1j*Lambda*s2*s2D**2 - 2*g2*1j*s2*np.cos(phi2) + 
           2*etaD2*np.sqrt(kappa2)*np.cos(phiD2) + 
           2*g2*1j**2*s2*np.sin(phi2) - 
           2*etaD2*np.sqrt(kappa2)*1j*np.sin(phiD2)))]
                        
         # Perform Euler integration step, second-order moments
        sol[n,(2*Nop):] = sol[n-1,(2*Nop):] + [dt*(-(Cs2s2*kappa2) + 2*Cs2s2*Delta2*1j + 
         Cs2s2*1j*Lambda + 6*Cs2Ds2*Cs2s2*1j*Lambda + 
         1j*Lambda*s2**2 + 2*Cs2Ds2*1j*Lambda*s2**2 + 
         4*Cs2s2*1j*Lambda*s2*s2D - 
         (1 + 2*Cs2Ds2)*g2*1j*np.cos(phi2) - 
         (1 + 2*Cs2Ds2)*g2*1j**2*np.sin(phi2)),
      -(dt*(Cs2Ds2*kappa2 - Cs2Ds2D*1j*Lambda*s2**2 + 
           Cs2s2*1j*Lambda*s2D**2 + 
           (Cs2Ds2D - Cs2s2)*g2*1j*np.cos(phi2) + 
           (Cs2Ds2D + Cs2s2)*g2*1j**2*np.sin(phi2))),
      -(dt*(Cs2Ds2D*kappa2 + 2*Cs2Ds2D*Delta2*1j + 
           Cs2Ds2D*1j*Lambda + 6*Cs2Ds2*Cs2Ds2D*1j*Lambda + 
           4*Cs2Ds2D*1j*Lambda*s2*s2D + 1j*Lambda*s2D**2 + 
           2*Cs2Ds2*1j*Lambda*s2D**2 - 
           (1 + 2*Cs2Ds2)*g2*1j*np.cos(phi2) + 
           (1 + 2*Cs2Ds2)*g2*1j**2*np.sin(phi2)))]
                                               
    ############################################################################
    
    return sol, T, qVarName



## Cross-Kerr corrected stiff-pump dynamics - unconditional evolution
def solveEOMS_DPA_Stiff_KerrCorr(parameters, y0, t0, tF, tS, noiseTraj=None):
    
    # Extract parameters
    [Delta2, g2, phi2, Lambda, kappa2, etaD2, phiD2, g4, PBar2, Nop, Nw] = parameters

    # Array of variable names
    qVarName=["s2","s2D","Cs2s2","Cs2Ds2","Cs2Ds2D"]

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
        [s2,s2D,Cs2s2,Cs2Ds2,Cs2Ds2D] = sol[n-1,:]
        
        # Perform Euler integration step, first-order moments
        sol[n,0:(2*Nop)] = sol[n-1,0:(2*Nop)] + [-0.5*(dt*kappa2*s2) + 
       dt*(1j*(Delta2-24*g4*(1+(np.abs(PBar2))**2))*s2 + 
          1j*Lambda*(2*Cs2Ds2*s2 + (Cs2s2 + s2**2)*s2D) - 
          g2*1j*s2D*(np.cos(phi2) + 1j*np.sin(phi2)) - 
          etaD2*np.sqrt(kappa2)*(np.cos(phiD2) + 1j*np.sin(phiD2))),
      -0.5*(dt*(2*Cs2Ds2D*1j*Lambda*s2 + kappa2*s2D + 
           2*(Delta2-24*g4*(1+(np.abs(PBar2))**2))*1j*s2D + 4*Cs2Ds2*1j*Lambda*s2D + 
           2*1j*Lambda*s2*s2D**2 - 2*g2*1j*s2*np.cos(phi2) + 
           2*etaD2*np.sqrt(kappa2)*np.cos(phiD2) + 
           2*g2*1j**2*s2*np.sin(phi2) - 
           2*etaD2*np.sqrt(kappa2)*1j*np.sin(phiD2)))]
                        
         # Perform Euler integration step, second-order moments
        sol[n,(2*Nop):] = sol[n-1,(2*Nop):] + [dt*(-(Cs2s2*kappa2) + 2*Cs2s2*((Delta2-24*g4*(1+(np.abs(PBar2))**2)))*1j + 
         Cs2s2*1j*Lambda + 6*Cs2Ds2*Cs2s2*1j*Lambda + 
         1j*Lambda*s2**2 + 2*Cs2Ds2*1j*Lambda*s2**2 + 
         4*Cs2s2*1j*Lambda*s2*s2D - 
         (1 + 2*Cs2Ds2)*g2*1j*np.cos(phi2) - 
         (1 + 2*Cs2Ds2)*g2*1j**2*np.sin(phi2)),
      -(dt*(Cs2Ds2*kappa2 - Cs2Ds2D*1j*Lambda*s2**2 + 
           Cs2s2*1j*Lambda*s2D**2 + 
           (Cs2Ds2D - Cs2s2)*g2*1j*np.cos(phi2) + 
           (Cs2Ds2D + Cs2s2)*g2*1j**2*np.sin(phi2))),
      -(dt*(Cs2Ds2D*kappa2 + 2*Cs2Ds2D*((Delta2-24*g4*(1+(np.abs(PBar2))**2)))*1j + 
           Cs2Ds2D*1j*Lambda + 6*Cs2Ds2*Cs2Ds2D*1j*Lambda + 
           4*Cs2Ds2D*1j*Lambda*s2*s2D + 1j*Lambda*s2D**2 + 
           2*Cs2Ds2*1j*Lambda*s2D**2 - 
           (1 + 2*Cs2Ds2)*g2*1j*np.cos(phi2) + 
           (1 + 2*Cs2Ds2)*g2*1j**2*np.sin(phi2)))]
                                               
    ############################################################################
    
    return sol, T, qVarName

