# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 12:58:38 2026

@author: David
"""

import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import eigvalsh

#==============================================================================
"""
# MODELO CONTINUO TBG

#==============================================================================

# DEFINCIÓN DE PARÁMETROS FÍSICOS: 

# Constantes físicas
hbar = 6.582119569e-16      # (eV*s)
vF = 0.925e6                # (m/s)
hbarv = hbar*vF*1e10        # (eV·Å)

# Parámetro de red
a = 2.46                    # Å (constante de red)

# Hopping interlayer
w = 0.110                   # eV

#==============================================================================

# DEFINCIÓN DE LOS VECTORES q DE MOIRÉ: 

kD = 4*np.pi/(3*a)

# Cálculo del ángulo de twist:
# Ángulo mágico (se calcula a partir de la condición α = 1/√3)
# α = w / (vF * k_θ), con k_θ = 2 K_D sin(θ/2)
# Despejamos θ: sin(θ/2) = w / (vF * 2 K_D * (1/√3))
alpha_crit = 1.0 / np.sqrt(3)
k_theta_crit = w / (hbarv * alpha_crit)
theta_crit = 2 * np.arcsin(k_theta_crit / (2 * kD))
theta_deg = np.degrees(theta_crit)
print(f"Ángulo mágico calculado: {theta_deg:.3f}°")
#theta_deg = 5
theta = np.radians(theta_deg)

k_theta = 2*kD*np.sin(theta/2)  

# Definimos vectores de Moiré

q1 = k_theta * np.array([0, -1])
q2 = k_theta * np.array([np.sqrt(3)/2, 1/2])
q3 = k_theta * np.array([-np.sqrt(3)/2, 1/2])

g1 = q2 - q1
g2 = q3 - q1

# Generamos red de vectores de Moiré G

def generate_G_vectors(Nshell):
    G_list = []
    for n1 in range(-Nshell, Nshell+1):
        for n2 in range(-Nshell, Nshell+1):
            if n1*n1 + n2*n2 + n1*n2 <= Nshell**2:
                G = n1*g1 + n2*g2
                G_list.append((n1,n2,G))
    return G_list

G_list = generate_G_vectors(4)
NG = len(G_list)

#==============================================================================

# DEFINCIÓN DE LAS MATRICES DE HOPPING T: 

phi = 2*np.pi/3

T1 = w * np.array([[1, 1], [1, 1]], dtype=complex)
T2 = w * np.array([[np.exp(-1j*phi), 1], [np.exp(1j*phi), np.exp(-1j*phi)]], dtype=complex)
T3 = w * np.array([[np.exp(1j*phi), 1], [np.exp(-1j*phi), np.exp(1j*phi)]], dtype=complex)

#==============================================================================

# CONSTRUCCIÓN DE LA MATRIZ HAMILTONIANO DE DIRAC: 

sigma_x = np.array([[0,1],[1,0]],dtype=complex)
sigma_y = np.array([[0,-1j],[1j,0]],dtype=complex)

def rotate(vec, angle):
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([c*vec[0] - s*vec[1], s*vec[0] + c*vec[1]])

def dirac(kvec):
    kx, ky = kvec
    return -hbarv*np.array([[0, kx-1j*ky], [kx+1j*ky, 0]], dtype=complex)

#==============================================================================

# CONTRUCCIÓN DE LA MATRIZ HAMILTONIANO BM: 

def BM_hamiltonian(k):
    H = np.zeros((4*NG,4*NG), dtype=complex)
    G_dict = {}
    for i,(n1,n2,G) in enumerate(G_list):
        G_dict[(n1,n2)] = i
    
    # Bloques de Dirac
    for i,(n1,n2,G) in enumerate(G_list):
        base = 4*i
        kG = k + G
        k1 = rotate(kG,+theta/2)
        k2 = rotate(kG,-theta/2)
        H[base:base+2, base:base+2] = dirac(k1)
        H[base+2:base+4, base+2:base+4] = dirac(k2)
    
    # Transferencia de momento T1
        H[base:base+2, base+2:base+4] += T1
        H[base+2:base+4, base:base+2] += T1.conj().T
        
    # Transferencia de momento T2
        vecino = (n1-1,n2)
        if vecino in G_dict:
            j = G_dict[vecino]
            base_j = 4*j
            H[base:base+2, base_j+2:base_j+4] += T2
            H[base_j+2:base_j+4, base:base+2] += T2.conj().T
        
    # Transferencia de momento T3
        vecino = (n1,n2-1)
        if vecino in G_dict:
            j = G_dict[vecino]
            base_j = 4*j
            H[base:base+2, base_j+2:base_j+4] += T3
            H[base_j+2:base_j+4, base:base+2] += T3.conj().T
    
    return H

#==============================================================================

# CONSTRUCCIÓN DEL CAMINO QUE SE TOMARÁ EN LAS GRÁFICAS: 

Gamma = np.array([0,0])

K_m = (2*q1 + q2)/3
M_m = q1/2

def interpolate(p1, p2, n):
    return np.array([
        p1 + (p2-p1)*i/(n-1)
        for i in range(n)])

nk = 150

path1 = interpolate(K_m, Gamma, 3*nk)
path2 = interpolate(Gamma, M_m, 2*nk)
path3 = interpolate(M_m, K_m, nk)

k_path = np.vstack([path1, path2, path3])

#==============================================================================

# CÁLCULO Y PLOT DE LAS BANDAS

bands = []
for kx, ky in k_path:
    H = BM_hamiltonian(np.array([kx,ky]))
    eigs = eigvalsh(H)
    N = eigs.size
    centro = N//2
    bands.append(eigs[centro-7:centro+7])

bands = np.array(bands)

plt.figure(figsize=(3,6))

for n in range(bands.shape[1]):
    plt.plot(bands[:,n], lw=1)

plt.ylabel('Energía (eV)')
plt.xticks([0, 3*nk, 5*nk, 6*nk-1], ['K','Gamma','M','K'])

plt.axvline(0*nk,color='k',ls='--',alpha=0.3)
plt.axvline(3*nk,color='k',ls='--',alpha=0.3)
plt.axvline(5*nk,color='k',ls='--',alpha=0.3)
plt.axvline(6*nk-1,color='k',ls='--',alpha=0.3)

plt.title(f'TBG θ={theta_deg}°')
plt.show()
"""
#==============================================================================

# MODELO CONTINUO MONOCAPA RASHBA

#==============================================================================

# DEFINCIÓN DE PARÁMETROS FÍSICOS: 

# Constantes físicas
hbar = 6.582119569e-16      # (eV*s)
vF = 0.925e6                   # (m/s)
hbarv = hbar*vF*10**10         # (eV·Å)

# Parámetro de red
a = 2.46                    # Å (constante de red)

# Parámetro de Rashba
lambda_R = 0.15                # eV

#==============================================================================

# DEFINCIÓN DE LOS VECTORES q DE MOIRÉ: 

kD = 4*np.pi/(3*a)

theta_deg = 0.75
theta = np.radians(theta_deg)

k_theta = 2*kD*np.sin(theta/2)  

# Vectores Qj
base1 = np.array([0,-1])
base2 = np.array([np.sqrt(3)/2,1/2])
base3 = np.array([-np.sqrt(3)/2,1/2])

Rtheta = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta), np.cos(theta)]])
q1 = k_theta*(Rtheta@base1)
q2 = k_theta*(Rtheta@base2)
q3 = k_theta*(Rtheta@base3) 

# Definimos vectores de Moiré

g1 = q2 - q1
g2 = q3 - q1

# Generamos red de vectores de Moiré G
def generate_G_vectors(Nshell):
    G_list = []
    for n1 in range(-Nshell, Nshell+1):
        for n2 in range(-Nshell, Nshell+1):
            if n1*n1 + n2*n2 + n1*n2 <= Nshell**2:
                G = n1*g1 + n2*g2
                G_list.append((n1,n2,G))
    return G_list

G_list = generate_G_vectors(4)
NG = len(G_list)

#==============================================================================

# DEFINCIÓN DE LA MATRIZ RASHBA: 

sigma_x = np.array([[0,1], [1,0]],dtype=complex)
sigma_y = np.array([[0,-1j], [1j,0]],dtype=complex)

s_x = sigma_x.copy()
s_y = sigma_y.copy()

R0 = lambda_R*(np.kron(sigma_x,s_y)-np.kron(sigma_y,s_x))

#==============================================================================

# CONSTRUCCIÓN DE LA MATRIZ HAMILTONIANO DE DIRAC: 

sigma_x = np.array([[0,1],[1,0]],dtype=complex)
sigma_y = np.array([[0,-1j],[1j,0]],dtype=complex)

def rotate(vec, angle):
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([c*vec[0] - s*vec[1], s*vec[0] + c*vec[1]])

def dirac(kvec):
    kx, ky = kvec
    return hbarv * np.array([[0, 0, kx - 1j*ky, 0],[0, 0, 0, kx - 1j*ky], [kx + 1j*ky, 0, 0, 0], [0, kx + 1j*ky, 0, 0]], dtype=complex)

#==============================================================================

# CONTRUCCIÓN DE LA MATRIZ HAMILTONIANO BM: 

def BM_hamiltonian(k):
    H = np.zeros((4*NG,4*NG), dtype=complex)
    G_dict = {}
    for i,(n1,n2,G) in enumerate(G_list):
        G_dict[(n1,n2)] = i
    
    # Bloques de Dirac
    for i,(n1,n2,G) in enumerate(G_list):
        base = 4*i
        kG = k + G
        H[base:base+4, base:base+4] = dirac(kG)
    
    # Transferencia de momento G
        H[base:base+4, base:base+4] += R0
        
    # Transferencia de momento G +- g1
        vecino = (n1-1,n2)
        if vecino in G_dict:
            j = G_dict[vecino]
            base_j = 4*j
            H[base:base+4, base_j:base_j+4] += R0
            H[base_j:base_j+4, base:base+4] += R0.conj().T
        
    # Transferencia de momento G +- g2
        vecino = (n1,n2-1)
        if vecino in G_dict:
            j = G_dict[vecino]
            base_j = 4*j
            H[base:base+4, base_j:base_j+4] += R0
            H[base_j:base_j+4, base:base+4] += R0.conj().T
    
    return H

#==============================================================================

# CONSTRUCCIÓN DEL CAMINO QUE SE TOMARÁ EN LAS GRÁFICAS: 

nk = 100
    
def construc_path(q_1, q_2, q_3):
    Gamma = np.array([0,0])
    G1 = q_2-q_3
    G2 = q_1-q_3
    K_m=(2*G1+G2)/3
    M_m = (q_1+q_2)/2
    def interpolate(p1, p2, n):
        return np.array([
            p1 + (p2-p1)*i/(n-1)
            for i in range(n)])
    path1 = interpolate(K_m, Gamma, 3*nk)
    path2 = interpolate(Gamma, M_m, 2*nk)
    path3 = interpolate(M_m, K_m, nk)
    return np.vstack([path1, path2, path3])

#==============================================================================

# BÚSQUEDA DEL ÁNGULO MÁGICO

def sweep_angles(theta_deg):
    candidatos = []
    tol = 1e-2
    for td in theta_deg:
        th = np.deg2rad(td)
        k_theta = 2*kD*np.sin(th/2) 
        Rtheta = np.array([[np.cos(th),-np.sin(th)],[np.sin(th), np.cos(th)]])
        q_1 = k_theta*(Rtheta@base1)
        q_2 = k_theta*(Rtheta@base2)
        q_3 = k_theta*(Rtheta@base3)
        k_path = construc_path(q_1, q_2, q_3)
        bands = []
        for k in k_path:
            H = BM_hamiltonian(k)
            eigs = eigvalsh(H)
            bands.append(eigs)
        bands = np.array(bands)
        mid=bands.shape[1]//2
        band=bands[:,mid]
        if band.max()-band.min() < tol:
            print(td)
            candidatos.append(td)
    return candidatos

thetas = np.linspace(0.2,5.0,80)
theta_deg = sweep_angles(thetas)
for td in theta_deg:
    theta = td * np.pi/180
    k_theta = 2*kD*np.sin(theta/2) 
    Rtheta = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta), np.cos(theta)]])
    q_1=k_theta*(Rtheta@base1)
    q_2=k_theta*(Rtheta@base2)
    q_3=k_theta*(Rtheta@base3)

#==============================================================================


#==============================================================================

# CÁLCULO Y PLOT DE LAS BANDAS

bands = []
k_path = construc_path(q1, q2, q3)
for kx, ky in k_path:
    H = BM_hamiltonian(np.array([kx,ky]))
    eigs = eigvalsh(H)
    N = eigs.size
    centro = N//2
    bands.append(eigs[centro-7:centro+7])

bands = np.array(bands)

plt.figure(figsize=(3,6))

for n in range(bands.shape[1]):
    plt.plot(bands[:,n], lw=1)

plt.ylabel('Energía (eV)')
plt.xticks([0, 3*nk, 5*nk, 6*nk-1], ['K','Gamma','M','K'])

plt.axvline(0*nk,color='k',ls='--',alpha=0.3)
plt.axvline(3*nk,color='k',ls='--',alpha=0.3)
plt.axvline(5*nk,color='k',ls='--',alpha=0.3)
plt.axvline(6*nk-1,color='k',ls='--',alpha=0.3)

plt.title(f'Modelo Continuo Rashba θ={theta_deg}°')
plt.show()
