#Preamble
import numpy as np
import scipy as sp

#Function to prepare for calculating filtered covariances
def GenMatforFiltCov(p):

    [t12, theta12,kappa, Nop, Nw] = p
    
    J = np.array([[-kappa/2,-1j*t12*np.exp(1j*theta12)],[1j*t12*np.exp(-1j*theta12),-kappa/2]])
    D = np.array([[-1j*t12*np.exp(1j*theta12),0],[0,1j*t12*np.exp(-1j*theta12)]])
    
    C_ss = sp.linalg.solve_sylvester(J,np.transpose(J),-D)

    # U = (1/np.sqrt(2))*np.array([[1,1],[-1j,1j]])
    U = (np.sqrt(kappa)/np.sqrt(2))*np.array([[1,1],[-1j,1j]])

    return J, D, C_ss, U


# Center frequency filtered Covariances
def DPA_FilteredCovCalcCentered(param):

    [J, D, C_ss, U, Delta, Tfilt, T] = param
    
    # Center frequency covariances
    Sigma_lO = 1/2*np.identity(2) -1/2*np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(J)),np.transpose(U)))) -1/2*np.matmul(U,np.matmul(np.linalg.inv(J),np.matmul(C_ss,np.transpose(U))))
    Sigma_oTm1 = -(1/(2*Tfilt))*np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(J)),np.matmul(np.linalg.inv(np.transpose(J)),np.transpose(U))))) -(1/(2*Tfilt))*np.matmul(U,np.matmul(np.linalg.inv(J),np.matmul(np.linalg.inv(J),np.matmul(C_ss,np.transpose(U)))))
    Sigma = Sigma_lO + Sigma_oTm1

    SigmaExact = (1/2*np.identity(2) -1/2*np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(J)),np.transpose(U)))) -1/2*np.matmul(U,np.matmul(np.linalg.inv(J),np.matmul(C_ss,np.transpose(U)))) 
              -(1/(2*Tfilt))*np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(J)),np.matmul(np.linalg.inv(np.transpose(J)),np.matmul((np.eye(np.shape(J)[0])-sp.linalg.expm(np.transpose(J)*Tfilt)),np.transpose(U)))))) -(1/(2*Tfilt))*np.matmul(U,np.matmul(np.linalg.inv(J),np.matmul(np.linalg.inv(J),np.matmul((np.eye(np.shape(J)[0])-sp.linalg.expm(J*Tfilt)),np.matmul(C_ss,np.transpose(U)))))))

    Sigma_TSmall = 1/2*np.identity(2) + (Tfilt/2)*np.matmul(U,np.matmul(C_ss,np.transpose(U)))

    return Sigma_lO, Sigma_oTm1, Sigma, SigmaExact, Sigma_TSmall


#Sideband +Delta filtered covariances
def DPA_FilteredCovCalcSidebandP(param):

    [J, D, C_ss, U, Delta, Tfilt, T] = param
    #Diagonalize the Jacobian
    N, P = np.linalg.eig(J)

    # Frequency dependent eigenvalue matrices
    N_pDelta = np.diag(N+1j*Delta)
    N_mDelta = np.diag(N-1j*Delta)
    
    #Define Pauli_Y and Identity in 2-dim
    PauliY = np.array([[0,-1j],[1j,0]])
    I_2 = np.identity(2)

    #Covariances at +Delta sideband
    Sigma_pDelta_lO = 1/2*I_2 -(1/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))

    Sigma_pDelta_oTm1 = (-(1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                         -(1/(8*Tfilt))*(np.exp(1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                  +np.exp(-1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))) )
    
    Sigma_pDelta = Sigma_pDelta_lO + Sigma_pDelta_oTm1

    Sigma_pDeltaExact = Sigma_pDelta_lO -((1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))) 
                         
                        +(1/(8*Tfilt))*(
                            np.exp(1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))) 
                                      +(1j/(2*Delta))*np.exp(1j*2*Delta*(T[-1]-Tfilt))*(1-np.exp(1j*Delta*2*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                    +np.exp(-1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                    +(-1j/(2*Delta))*np.exp(-1j*2*Delta*(T[-1]-Tfilt))*(1-np.exp(-1j*Delta*2*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                    +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                    +(-1j/(2*Delta))*np.exp(1j*2*Delta*T[-1])*(1-np.exp(-1j*2*Delta*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                    +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))   
                                    +(1j/(2*Delta))*np.exp(-1j*2*Delta*T[-1])*(1-np.exp(1j*2*Delta*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))) ) )
    
    Sigma_pDelta_TSmall = 1/2*I_2 + ((Tfilt/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))
                                              +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))
                                    +(Tfilt/16)*(np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(1j*2*Delta*T[-1])*(-1j*2*Delta)*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                                -np.exp(1j*2*Delta*T[-1])*(-1j*2*Delta)*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                                +np.exp(-1j*2*Delta*T[-1])*(1j*2*Delta)*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                                -np.exp(-1j*2*Delta*T[-1])*(1j*2*Delta)*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))) ))

    return Sigma_pDelta_lO, Sigma_pDelta_oTm1, Sigma_pDelta, Sigma_pDeltaExact, Sigma_pDelta_TSmall


#Sideband -Delta filtered covariances
def DPA_FilteredCovCalcSidebandM(param):

    [J, D, C_ss, U, Delta, Tfilt, T] = param
    
    #Diagonalize the Jacobian
    N, P = np.linalg.eig(J)

    # Frequency dependent eigenvalue matrices
    N_pDelta = np.diag(N+1j*Delta)
    N_mDelta = np.diag(N-1j*Delta)
    
    #Define Pauli_Y and Identity in 2-dim
    PauliY = np.array([[0,-1j],[1j,0]])
    I_2 = np.identity(2)

    #Covariances at -Delta sideband
    Sigma_mDelta_lO = 1/2*I_2 -(1/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
    
    Sigma_mDelta_oTm1 = (-(1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                         -(1/(8*Tfilt))*(np.exp(-1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                  +np.exp(1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))) )
    
    Sigma_mDelta = Sigma_mDelta_lO + Sigma_mDelta_oTm1
    
    Sigma_mDeltaExact = Sigma_mDelta_lO -((1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))) 
                         
                        +(1/(8*Tfilt))*(
                            np.exp(1j*2*(-Delta)*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))) 
                                      +(1j/(2*(-Delta)))*np.exp(1j*2*(-Delta)*(T[-1]-Tfilt))*(1-np.exp(1j*(-Delta)*2*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                    +np.exp(-1j*2*(-Delta)*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                    +(-1j/(2*(-Delta)))*np.exp(-1j*2*(-Delta)*(T[-1]-Tfilt))*(1-np.exp(-1j*(-Delta)*2*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                    +np.exp(1j*2*(-Delta)*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                    +(-1j/(2*(-Delta)))*np.exp(1j*2*(-Delta)*T[-1])*(1-np.exp(-1j*2*(-Delta)*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                    +np.exp(-1j*2*(-Delta)*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))   
                                    +(1j/(2*(-Delta)))*np.exp(-1j*2*(-Delta)*T[-1])*(1-np.exp(1j*2*(-Delta)*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))) ) )
    
    Sigma_mDelta_TSmall = 1/2*I_2 + ((Tfilt/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))
                                              +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))
                                    +(Tfilt/16)*(np.exp(1j*2*(-Delta)*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(1j*2*(-Delta)*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(-1j*2*(-Delta)*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(-1j*2*(-Delta)*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(1j*2*(-Delta)*T[-1])*(-1j*2*(-Delta))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                                -np.exp(1j*2*(-Delta)*T[-1])*(-1j*2*(-Delta))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                                +np.exp(-1j*2*(-Delta)*T[-1])*(1j*2*(-Delta))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                                -np.exp(-1j*2*(-Delta)*T[-1])*(1j*2*(-Delta))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))) ))
    
    
    return Sigma_mDelta_lO, Sigma_mDelta_oTm1, Sigma_mDelta, Sigma_mDeltaExact, Sigma_mDelta_TSmall


#Sideband cross +-Delta filtered covariances
def DPA_FilteredCovCalcSidebandPM(param):

    [J, D, C_ss, U, Delta, Tfilt, T] = param
    
    #Diagonalize the Jacobian
    N, P = np.linalg.eig(J)

    # Frequency dependent eigenvalue matrices
    N_pDelta = np.diag(N+1j*Delta)
    N_mDelta = np.diag(N-1j*Delta)
    
    #Define Pauli_Y and Identity in 2-dim
    PauliY = np.array([[0,-1j],[1j,0]])
    I_2 = np.identity(2)


    #Cross-covariances between +-Delta
    Sigma_pmDelta_lO = -(1/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
    
    Sigma_pmDelta_oTm1 = (-(1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                         -(1/(8*Tfilt))*(np.exp(1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                  +np.exp(-1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))) )
    
    
    Sigma_pmDelta = Sigma_pmDelta_lO + Sigma_pmDelta_oTm1
    
    Sigma_pmDeltaExact = Sigma_pmDelta_lO -((1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))) 
                         
                        +(1/(8*Tfilt))*(
                            np.exp(1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))) 
                                      +(1j/(2*Delta))*np.exp(1j*2*Delta*(T[-1]-Tfilt))*(1-np.exp(1j*Delta*2*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                    +np.exp(-1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                    +(-1j/(2*Delta))*np.exp(-1j*2*Delta*(T[-1]-Tfilt))*(1-np.exp(-1j*Delta*2*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                    +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                    +(-1j/(2*Delta))*np.exp(1j*2*Delta*T[-1])*(1-np.exp(-1j*2*Delta*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                    +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))   
                                    +(1j/(2*Delta))*np.exp(-1j*2*Delta*T[-1])*(1-np.exp(1j*2*Delta*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))) ) )
    
    Sigma_pmDelta_TSmall =  ((Tfilt/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))
                                              +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))
                                    +(Tfilt/16)*(np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(1j*2*Delta*T[-1])*(-1j*2*Delta)*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                                -np.exp(1j*2*Delta*T[-1])*(-1j*2*Delta)*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                                +np.exp(-1j*2*Delta*T[-1])*(1j*2*Delta)*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                                -np.exp(-1j*2*Delta*T[-1])*(1j*2*Delta)*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))) ))

    return Sigma_pmDelta_lO, Sigma_pmDelta_oTm1, Sigma_pmDelta, Sigma_pmDeltaExact, Sigma_pmDelta_TSmall


#Sideband cross +-Delta filtered covariances
def DPA_FilteredCovCalcSidebandMP(param):

    [J, D, C_ss, U, Delta, Tfilt, T] = param
    
    #Diagonalize the Jacobian
    N, P = np.linalg.eig(J)

    # Frequency dependent eigenvalue matrices
    N_pDelta = np.diag(N+1j*Delta)
    N_mDelta = np.diag(N-1j*Delta)
    
    #Define Pauli_Y and Identity in 2-dim
    PauliY = np.array([[0,-1j],[1j,0]])
    I_2 = np.identity(2)


    #Cross-covariances between -+Delta
    Sigma_mpDelta_lO = -(1/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
    
    Sigma_mpDelta_oTm1 = (-(1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                         -(1/(8*Tfilt))*(np.exp(-1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                  +np.exp(1j*2*Delta*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                  +np.exp(-1j*2*Delta*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                  +np.exp(1j*2*Delta*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))) )
    
    Sigma_mpDelta = Sigma_mpDelta_lO + Sigma_mpDelta_oTm1
    
    Sigma_mpDeltaExact = Sigma_mpDelta_lO -((1/(8*Tfilt))*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))) 
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                  +np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                  +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))) 
                         
                        +(1/(8*Tfilt))*(
                            np.exp(1j*2*(-Delta)*(T[-1]-Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))) 
                                      +(1j/(2*(-Delta)))*np.exp(1j*2*(-Delta)*(T[-1]-Tfilt))*(1-np.exp(1j*(-Delta)*2*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))) 
                                    +np.exp(-1j*2*(-Delta)*(T[-1]-Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))))
                                    +(-1j/(2*(-Delta)))*np.exp(-1j*2*(-Delta)*(T[-1]-Tfilt))*(1-np.exp(-1j*(-Delta)*2*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))) 
                                    +np.exp(1j*2*(-Delta)*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(N_pDelta),np.matmul((I_2-sp.linalg.expm(N_pDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))))
                                    +(-1j/(2*(-Delta)))*np.exp(1j*2*(-Delta)*T[-1])*(1-np.exp(-1j*2*(-Delta)*Tfilt))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                    +np.exp(-1j*2*(-Delta)*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(N_mDelta),np.matmul((I_2-sp.linalg.expm(N_mDelta*Tfilt)),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))))   
                                    +(1j/(2*(-Delta)))*np.exp(-1j*2*(-Delta)*T[-1])*(1-np.exp(1j*2*(-Delta)*Tfilt))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(I_2,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY))))))))) ) )
    
    Sigma_mpDelta_TSmall = ((Tfilt/8)*(np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))
                                              +np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))
                                    +(Tfilt/16)*(np.exp(1j*2*(-Delta)*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(1j*2*(-Delta)*T[-1])*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY)))))))))
                                                +np.exp(-1j*2*(-Delta)*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(N_pDelta,np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(-1j*2*(-Delta)*T[-1])*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(N_mDelta,np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))))
                                                +np.exp(1j*2*(-Delta)*T[-1])*(-1j*2*(-Delta))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                                -np.exp(1j*2*(-Delta)*T[-1])*(-1j*2*(-Delta))*np.matmul((I_2+PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2+PauliY))))))))
                                                +np.exp(-1j*2*(-Delta)*T[-1])*(1j*2*(-Delta))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(C_ss,np.matmul(np.linalg.inv(np.transpose(P)),np.matmul(np.linalg.inv(N_mDelta),np.matmul(np.transpose(P),np.matmul(np.transpose(U),(I_2-PauliY))))))))
                                                -np.exp(-1j*2*(-Delta)*T[-1])*(1j*2*(-Delta))*np.matmul((I_2-PauliY),np.matmul(U,np.matmul(P,np.matmul(np.linalg.inv(N_pDelta),np.matmul(np.linalg.inv(P),np.matmul(C_ss,np.matmul(np.transpose(U),(I_2-PauliY)))))))) ))
    

    return Sigma_mpDelta_lO, Sigma_mpDelta_oTm1, Sigma_mpDelta, Sigma_mpDeltaExact, Sigma_mpDelta_TSmall


#Sideband Cross I-Q covariances
def DPA_FiltCovCalcCross(Sigma_pDelta,Sigma_pmDelta,Sigma_mDelta,Sigma_mpDelta):

    Sigma_IpQm_Delta = np.array([[Sigma_pDelta[0,0],Sigma_pmDelta[0,1]],[Sigma_pmDelta[0,1],Sigma_mDelta[1,1]]])
    Sigma_ImQp_Delta = np.array([[Sigma_mDelta[0,0],Sigma_mpDelta[0,1]],[Sigma_mpDelta[0,1],Sigma_pDelta[1,1]]])
    Sigma_IpIm_Delta = np.array([[Sigma_pDelta[0,0],Sigma_pmDelta[0,0]],[Sigma_pmDelta[0,0],Sigma_mDelta[0,0]]])
    Sigma_QpQm_Delta = np.array([[Sigma_pDelta[1,1],Sigma_pmDelta[1,1]],[Sigma_pmDelta[1,1],Sigma_mDelta[1,1]]])

    return Sigma_IpQm_Delta, Sigma_ImQp_Delta, Sigma_IpIm_Delta, Sigma_QpQm_Delta
