
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import eigvalsh
"""
#==============================================================================

# MODELO DE KANE-MELE

#==============================================================================

#==============================================================================
# Parámetros físicos
#==============================================================================

hbar = 1.0
vF = 1.0

lambda_SO = 0.#15
lambda_R  = 0.08
lambda_v  = 0.#05

tau = 1   # K valley

#==============================================================================
# Hamiltoniano Kane-Mele
#==============================================================================

def H_kane_mele(kx, ky):
    gamma = hbar*vF*(tau*kx - 1j*ky)
    gamma_c = np.conjugate(gamma)

    H = np.array([
        [ lambda_v + lambda_SO,  0,  gamma,  0 ],
        [ 0, lambda_v - lambda_SO, 2j*lambda_R, gamma ],
        [ gamma_c, -2j*lambda_R, -lambda_v - lambda_SO, 0 ],
        [ 0, gamma_c, 0, -lambda_v + lambda_SO ]], dtype=complex)
    return H

#==============================================================================
# Cálculo bandas
#==============================================================================

kvals = np.linspace(-1.5, 1.5, 600)
bands = []

for kx in kvals:
    ky = 0
    H = H_kane_mele(kx, ky)
    eigvals = np.linalg.eigvalsh(H)
    bands.append(eigvals)
    
bands = np.array(bands)

#==============================================================================
# Plot
#==============================================================================

plt.figure(figsize=(7,5))

for i in range(4):
    plt.plot(kvals, bands[:,i])

plt.xlabel(r"$k_x$")
plt.ylabel("Energía")
plt.title("Modelo Kane-Mele con Rashba")

plt.grid(True)

plt.show()

#==============================================================================

#==============================================================================

#==============================================================================

# MODELO BG CON BERNAL STACKING

#==============================================================================
# Parámetros físicos
#==============================================================================

hbar = 1.0
vF = 1.0

gamma_l = 0.4

tau = 1   # K valley

#==============================================================================
# Hamiltoniano Kane-Mele
#==============================================================================

def H_bernal(kx, ky):
    gamma = hbar*vF*(tau*kx - 1j*ky)
    gamma_c = np.conjugate(gamma)

    H = np.array([
        [ 0, gamma_c, 0,  0 ],
        [ gamma, 0, gamma_l, 0 ],
        [ 0, gamma_l, 0, gamma_c ],
        [ 0, 0, gamma, 0 ]], dtype=complex)
    return H

#==============================================================================
# Cálculo bandas
#==============================================================================

kvals = np.linspace(-1.5, 1.5, 600)
bands = []

for kx in kvals:
    ky = 0
    H = H_bernal(kx, ky)
    eigvals = np.linalg.eigvalsh(H)
    bands.append(eigvals)
    
bands = np.array(bands)

#==============================================================================
# Plot
#==============================================================================

plt.figure(figsize=(7,5))

for i in range(4):
    plt.plot(kvals, bands[:,i])

plt.xlabel(r"$k_x$")
plt.ylabel("Energía")
plt.title("Modelo BG con Bernal Stacking")

plt.grid(True)

plt.show()

#==============================================================================
"""
#==============================================================================
"""
#==============================================================================

# APROXIMACIÓN TRUNCADA 20X20 DEL HAMILTONIANO (TBG)

#==============================================================================

# DEFINCIÓN DE PARÁMETROS FÍSICOS: 

# Constantes físicas
hbar = 6.582119569e-16      # (eV*s)
vF = 0.925e6                   # (m/s)
hbarv = hbar*vF*10**10         # (eV·Å)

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
theta_deg = 5
theta = np.radians(theta_deg)

k_theta = 2*kD*np.sin(theta/2)  

# Definimos array de vectores de Moiré
Q = np.zeros((9,2), dtype=complex)

# "PRIMERA CORONA" DE VECTORES q
Rtheta = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta), np.cos(theta)]])

base1=np.array([0,-1])
base2=np.array([np.sqrt(3)/2,1/2])
base3=np.array([-np.sqrt(3)/2,1/2])

Q[0]=k_theta*(Rtheta@base1)
Q[1]=k_theta*(Rtheta@base2)
Q[2]=k_theta*(Rtheta@base3)

# "SEGUNDA CORONA" DE VECTORES q
Q[3] = Q[1] - Q[0]
Q[4] = Q[2] - Q[0]
Q[5] = Q[2] - Q[1]
Q[6] = Q[0] - Q[1]
Q[7] = Q[0] - Q[2]
Q[8] = Q[1] - Q[2]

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

def dirac_hamiltonian(kx, ky, theta):
    return - hbarv * np.array([[0, np.exp(+1j*theta) * (kx - 1j*ky)], [np.exp(-1j*theta) * (kx + 1j*ky), 0]], dtype=complex)

#==============================================================================

# CONTRUCCIÓN DE LA MATRIZ HAMILTONIANO BM: 

def BM_hamiltonian(kx, ky):

    H = np.zeros((20,20), dtype=complex)

    # bloque central
    H[0:2,0:2] = dirac_hamiltonian(kx, ky, theta/2)

    # momentos desplazados
    for i in range(9):
        kx_i = kx + Q[i, 0]
        ky_i = ky + Q[i, 1]
        idx = 2 + 2*i
        H[idx:idx+2, idx:idx+2] = dirac_hamiltonian(kx_i, ky_i, -theta/2)

    # hopping interlayer (nodo central a "primera corona")
    H[0:2,2:4] = T1
    H[2:4,0:2] = T1.conj().T

    H[0:2,4:6] = T2
    H[4:6,0:2] = T2.conj().T

    H[0:2,6:8] = T3
    H[6:8,0:2] = T3.conj().T
    
    # hopping interlayer ("primera corona" a "segunda corona")
    # NODO Q_1
    H[2:4,6:8] = T2.conj().T
    H[6:8,2:4] = T2

    H[2:4,8:10] = T3.conj().T
    H[8:10,2:4] = T3
    
    # NODO Q_2
    H[4:6,10:12] = T3.conj().T
    H[10:12,4:6] = T3

    H[4:6,12:14] = T1.conj().T
    H[12:14,4:6] = T1
    
    # NODO Q_3
    H[6:8,14:16] = T1.conj().T
    H[14:16,6:8] = T1

    H[6:8,16:18] = T2.conj().T
    H[16:18,6:8] = T2
    
    return H

#==============================================================================

# CONSTRUCCIÓN DEL CAMINO QUE SE TOMARÁ EN LAS GRÁFICAS: 

Gamma = np.array([0,0])

K_m = (2*Q[0] + Q[1])/3
M_m = Q[0]/2

def interpolate(p1, p2, n):
    return np.array([
        p1 + (p2-p1)*i/(n-1)
        for i in range(n)])

nk = 300

path1 = interpolate(K_m, Gamma, 3*nk)
path2 = interpolate(Gamma, M_m, 2*nk)
path3 = interpolate(M_m, K_m, nk)

k_path = np.vstack([path1, path2, path3])

#==============================================================================

# CÁLCULO Y PLOT DE LAS BANDAS

bands = []

for kx, ky in k_path:
    H = BM_hamiltonian(kx, ky)
    eigs = eigvalsh(H)
    bands.append(eigs)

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

#==============================================================================

#==============================================================================
"""
#==============================================================================

# ANALOGÍA MODELO RASHBA 16x16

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
base1=np.array([0,-1])
base2=np.array([np.sqrt(3)/2,1/2])
base3=np.array([-np.sqrt(3)/2,1/2])

Rtheta = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta), np.cos(theta)]])
q_1=k_theta*(Rtheta@base1)
q_2=k_theta*(Rtheta@base2)
q_3=k_theta*(Rtheta@base3)

#==============================================================================

# DEFINCIÓN DE LA MATRIZ RASHBA: 

R = lambda_R * np.array([[0, 0, 0, 0],[0, 0, 2*1j, 0], [0, -2*1j, 0, 0], [0, 0, 0, 0]], dtype=complex)

#==============================================================================

# CONSTRUCCIÓN DE LA MATRIZ HAMILTONIANO DE DIRAC: 

sigma_x = np.array([[0,1],[1,0]],dtype=complex)
sigma_y = np.array([[0,-1j],[1j,0]],dtype=complex)

def dirac_hamiltonian(k):
    kx, ky = k
    return hbarv * np.array([[0, 0, kx - 1j*ky, 0],[0, 0, 0, kx - 1j*ky], [kx + 1j*ky, 0, 0, 0], [0, kx + 1j*ky, 0, 0]], dtype=complex)

#==============================================================================

# CONTRUCCIÓN DE LA MATRIZ HAMILTONIANO BM: 

def BM_hamiltonian(k):

    H = np.zeros((16,16), dtype=complex)
    kx, ky = k

    # bloque central
    H[0:4,0:4] = dirac_hamiltonian(k)

    # momentos desplazados
    H[4:8,4:8] = dirac_hamiltonian(k + q_1)
    H[8:12,8:12] = dirac_hamiltonian(k + q_2)
    H[12:16,12:16] = dirac_hamiltonian(k + q_3)

    # efecto Rashba (nodo central a "primera corona")
    H[0:4,4:8] = R
    H[4:8,0:4] = R.conj().T

    H[0:4,8:12] = R
    H[8:12,0:4] = R.conj().T

    H[0:4,12:16] = R
    H[12:16,0:4] = R.conj().T
    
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
    tol = 1e-1
    for td in theta_deg:
        th=np.deg2rad(td)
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

# CÁLCULO Y PLOT DE LAS BANDAS

bands = []

k_path = construc_path(q_1, q_2, q_3)
for k in k_path:
    H = BM_hamiltonian(k)
    eigs = eigvalsh(H)
    bands.append(eigs)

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

plt.title(f'Modelo Rashba θ={theta_deg}°')
plt.show()
