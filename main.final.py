"""
This script is written by Jelle van Edig in May 2026 and simulates a Variational Quantum Algorithm (VQA).
The Ansatz_gate function (slightly modified) and the Gram-Schmidt orthogonalization were provided by Sergio Bengoechea.
Although the simulation achieves identical results without these components, they have been included for the sake of completeness.
For computational efficiency, the block encoding could be computed only once; however, this does not affect the final output.
Coded with AI assistance'
"""

import numpy as np
from numpy import *
import pandas as pd
import matplotlib.pyplot as plt
import scipy.linalg
import matplotlib.path as mpath
import nlopt
import matplotlib.colors as mcolors

###################
# Input Data
###################
df = pd.read_csv('Exported Fortran Data/oben16/Matrix_A_Export_5.csv', header=None) # !!! Change Filename here !!!
A = df.to_numpy() 
if A.size == 1024: 
    A = A.reshape(32, 32)

df = pd.read_csv('Exported Fortran Data/oben16/Vector_b_Export_5.csv', header=None) # !!! Change Filename here !!!
b = df.to_numpy().flatten() 

###################
# Ansatz
###################
def get_angles(x):
    lamb_c = []
    i = 0
    while i < len(x) - 1:
        hilf = 1.0
        j = 0
        while j < i:
            hilf *= np.sin(lamb_c[j]) + 1e-10
            j += 1      
        angle = np.arccos(np.clip(x[i] / hilf, -1, 1))
        lamb_c.append(float(angle)) 
        i += 1      
    return np.array(lamb_c)

def get_vector(angles):
    U = []    
    i = 0
    while i < len(angles) + 1:
        val = 1.0
        j = 0
        while j < i:
            val *= np.sin(angles[j]) 
            j += 1
        if i < len(angles):     
            val *= np.cos(angles[i])   
        U.append(val)
        i += 1
    return np.array(U)

###################
# Quantum Function Evaluation
###################

# builds a unitary gate to get the vector in the circut
def ansatz_gate(theta, nq):
    u = np.copy(theta) 
    Uk = np.random.rand(2**nq, 2**nq)
    Uk[:, 0] = u 
    Uni = gramschmidt(Uk)

    return Uni

# for the ansatz_gate
def gramschmidt(V):
    n, k = V.shape
    U = np.zeros((n, k))
    U[:, 0] = V[:, 0] / np.linalg.norm(V[:, 0])
    
    for i in range(1, k):
        U[:, i] = V[:, i]
        for j in range(i):
            U[:, i] = U[:, i] - np.dot(U[:, j], U[:, i]) * U[:, j]
        U[:, i] = U[:, i] / np.linalg.norm(U[:, i])
    
    return U

def term_1(x, lamb_0, A): 
    ket0 = np.array([1.0, 0.0])
    ket1 = np.array([0.0, 1.0])
    P0 = np.outer(ket0, ket0) 
    P1 = np.outer(ket1, ket1)
    H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]])
    Z = np.array([[1, 0], [0, -1]]) 

    N = 32 # Matrix length
    nq = 5 # number of qubits
    x_initial = np.zeros(32)
    x_initial[0] = 1
    x_vector = get_vector(x)
    Gate_U = ansatz_gate(x_vector, nq) 
    x_quanten = Gate_U @ x_initial

    # Block Encoding
    M = A.T @ A  # Matrix Term 1
    alpha = np.linalg.norm(M, ord=2) # for scaling M
    M_tilde = M / alpha # scaling alpha
    I = np.eye(N) # I Matrix
    sqrt_term = scipy.linalg.sqrtm(I - M_tilde.T @ M_tilde) # side terms
    B_M = np.block([                    # Building Matrix together
        [M_tilde,   sqrt_term],
        [sqrt_term, -M_tilde] ])

    I_64 = np.eye(64)
    # Build Psi_0
    psi_data = np.kron(ket0, x_quanten) # 64
    psi_0 = np.kron(ket0, psi_data)  #  128 

    # build gatter
    Gate_H1 = np.kron(H, I_64)  # first hadamard gatter, bring H to size
    # like qnpu: if anquilla 0 nothing happens, if anquilla 1 aplay B_M
    Gate_CU = np.kron(P0, I_64) + np.kron(P1, B_M) 
    Gate_H2 = np.kron(H, I_64) # second hadamard gatter, bring H to size
    Observable_Z = np.kron(Z, I_64) # observable gatter, bring Z to size

    # starting simulation
    psi_1 = Gate_H1 @ psi_0
    psi_2 = Gate_CU @ psi_1
    psi_final = Gate_H2 @ psi_2

    # mesurement
    exp_z = np.real(psi_final.conj().T @ Observable_Z @ psi_final)
    # scaled results
    value_term_1 = exp_z * alpha * lamb_0**2 

    return float(value_term_1)

def term_2(x, lamb_0, A, b): 
    # 1. Bipartite Matrix (Hermitisierung)
    W = np.block([
        [np.zeros((32, 32)), A],
        [A.T, np.zeros((32, 32))]
    ])

    nq = 6 # number of qubits
    x_initial = np.zeros(64)
    x_initial[0] = 1

    x_vector = get_vector(x)
    norm_b = np.linalg.norm(b)
    b = b / norm_b
    v = np.concatenate([b, x_vector])
    norm_v = np.linalg.norm(v) 
    v_vector = v / norm_v  
    Gate_U = ansatz_gate(v_vector, nq) 
    v_quanten = Gate_U @ x_initial
    
    ket0 = np.array([1.0, 0.0])
    ket1 = np.array([0.0, 1.0])
    P0 = np.outer(ket0, ket0) # builds the "filter"
    P1 = np.outer(ket1, ket1)
    H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]])
    Z = np.array([[1, 0], [0, -1]]) # observer gate 

    # Block Encoding
    alpha = np.linalg.norm(W, ord=2) # for scaling W, spectral norm
    W_tilde = W / alpha # scaling alpha
    dim_W = 64
    I_W = np.eye(dim_W)   
    sqrt_term = scipy.linalg.sqrtm(I_W - W_tilde.T @ W_tilde) 
    B_M = np.block([                    # Building Matrix together
        [W_tilde,   sqrt_term],
        [sqrt_term, -W_tilde] ])

    dim_BM = 128
    I_BM = np.eye(dim_BM)

    # Build Psi_0
    psi_data = np.kron(ket0, v_quanten) # Untere Hälfte ist 0
    psi_0 = np.kron(ket0, psi_data)  

    # build gatter
    Gate_H1 = np.kron(H, I_BM)  # first hadamard gatter
    Gate_CU = np.kron(P0, I_BM) + np.kron(P1, B_M) # controlled block encoding
    Gate_H2 = np.kron(H, I_BM) # second hadamard gatter
    Observable_Z = np.kron(Z, I_BM) # observable gatter

    # starting simulation
    psi_1 = Gate_H1 @ psi_0
    psi_2 = Gate_CU @ psi_1
    psi_final = Gate_H2 @ psi_2

    # measurement
    exp_z = np.real(psi_final.conj().T @ Observable_Z @ psi_final)
    # scaling results back
    value_term_2 = 2 * norm_b * lamb_0 * alpha * exp_z

    return float(value_term_2)

def compute_cost(x, lamb_0, A, b):
    raw_cost = term_1(x, lamb_0, A) - term_2(x, lamb_0, A, b) + b.conj().T @ b
    return np.real(raw_cost).item()   

def cost_wrapper(w, A, b):
    v = w[:-1]      
    lamb_0 = w[-1]       
    x_norm = v 
    return compute_cost(x_norm, lamb_0, A, b)

#####################
# Gradient
#####################
cost_history = []
def myfunc(w, grad):
    if grad.size > 0:
        eps = 1e-6
        for i in range(len(w)):
            w_plus = w.copy()
            w_plus[i] += eps
            w_minus = w.copy()
            w_minus[i] -= eps
            grad[i] = (cost_wrapper(w_plus, A, b) - cost_wrapper(w_minus, A, b)) / (2 * eps)
            
    current_cost = cost_wrapper(w, A, b)
    cost_history.append(current_cost) 
    # if iter_counter % 10 == 0:
        # print(current_cost)
    return current_cost

#########################
#Post Processing
#########################
def calculate_postprocessing(geom_file, loesungsvektor, alpha_deg):
    """
    Calculates the pressure distribution and aerodynamic coefficients. 
    Corresponds to the subroutines `druck()` and `beiwert()` from `post.F90`.
    Coded with AI assistence
    """  
    # 1. load gemoetry
    df_geom = pd.read_csv(geom_file) # !!! CHANGE FILENAME IF NECESSARY !!!
    x_nodes = df_geom['x'].to_numpy() # to use np
    y_nodes = df_geom['y'].to_numpy()
    
    N = len(x_nodes) - 1  # number of Panels
    
    # 2. seperate solution x (source and vortex)
    q = loesungsvektor[:-1]
    gamma = loesungsvektor[-1]
    
    # 3. calculating geometric panel parameters
    dx = x_nodes[1:] - x_nodes[:-1] # for length and 
    dy = y_nodes[1:] - y_nodes[:-1]
    distanz = np.sqrt(dx**2 + dy**2) #length panel
    
    costhe = dx / distanz # cos of the angle of the panel to the horizon
    sinthe = dy / distanz
    
    xmid = 0.5 * (x_nodes[:-1] + x_nodes[1:]) # center of panel
    ymid = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    
    # 4. tangential velocety and induction
    alpha_rad = np.radians(alpha_deg) # deg to rad
    vtang = np.cos(alpha_rad) * costhe + np.sin(alpha_rad) * sinthe # velocety from free flow(is normed to one so not mentioned)
   
    # j induzierend
    # i induziert
    for i in range(N): # for each panel...
        for j in range(N): # ... go over all panels
            if i == j:
                # selfinduction: 
                flog = 0.0 # source (because source in normal direction)
                ftan = np.pi # vortex (because in tangential direction)
            else:
                # alien induction (höhö)
                dxj = xmid[i] - x_nodes[j] # distances
                dxjp = xmid[i] - x_nodes[j+1]
                dyj = ymid[i] - y_nodes[j]
                dyjp = ymid[i] - y_nodes[j+1]
                
                flog = 0.5 * np.log((dxjp**2 + dyjp**2) / (dxj**2 + dyj**2)) # kind of integral rewritten. see HU UE I
                ftan = np.arctan2(dyjp*dxj - dxjp*dyj, dxjp*dxj + dyjp*dyj) # for vortex
            
            ctimtj = costhe[i]*costhe[j] + sinthe[i]*sinthe[j] # bring velocety from j to tangential from i
            stimtj = sinthe[i]*costhe[j] - sinthe[j]*costhe[i]
            
            aa = (1.0 / (2.0 * np.pi)) * (ftan * ctimtj + flog * stimtj) # Influence coefficients
            b  = (1.0 / (2.0 * np.pi)) * (flog * ctimtj - ftan * stimtj)
            
            vtang[i] = vtang[i] - b * q[j] + gamma * aa # bring it all together

    # 5. local pressure coefficient
    cp = 1.0 - vtang**2
    
    # difference first-last pannel v
    print(f"tangential Velocety first-last pannel differenz : {vtang[0]+vtang[30]}")

    # 6. aerodynemic coefficients 
    cfx = np.sum(cp * dy) # forces x and y direction (pressure times projected length)
    cfy = np.sum(-cp * dx)
    cm  = np.sum(cp * (dx * xmid + dy * ymid))
    
    cw = cfx * np.cos(alpha_rad) + cfy * np.sin(alpha_rad) # for rotaiting the profile not the fluid around
    ca = cfy * np.cos(alpha_rad) - cfx * np.sin(alpha_rad)

    # cheking results 
    Q_i = q * distanz 
    qsum = np.sum(Q_i)
    print(f"Summ Sources (qsum): {qsum:.8e}")
    
    return xmid, ymid, cp, ca, cw, cm

def calculate_flow_field(geom_file, loesungsvektor, alpha_deg, x_bounds=(-0.5, 1.5), y_bounds=(-0.5, 0.5), resolution=500, U_inf=1):
    """
    Calculates the 2D flow field (u, v) around the airfoil in the wind-fixed coordinate system.
    great similarity to calculate_postprocessing, could have been one function 
    Coded with AI assistence
    """
    # loading
    df_geom = pd.read_csv(geom_file)
    x_nodes_orig = df_geom['x'].to_numpy()
    y_nodes_orig = df_geom['y'].to_numpy()
    
    N = len(x_nodes_orig) - 1
    q = loesungsvektor[:-1]
    gamma = loesungsvektor[-1]
    
    # transforming so the profile is rotated not the fluid
    alpha_rad = np.radians(alpha_deg)
    cos_a = np.cos(alpha_rad)
    sin_a = np.sin(alpha_rad)
    x_nodes = x_nodes_orig * cos_a + y_nodes_orig * sin_a
    y_nodes = -x_nodes_orig * sin_a + y_nodes_orig * cos_a
    
    # building the mesh
    x_1d = np.linspace(x_bounds[0], x_bounds[1], resolution)
    y_1d = np.linspace(y_bounds[0], y_bounds[1], resolution)
    X, Y = np.meshgrid(x_1d, y_1d) # big array for calculating simultainyesly 
    
    # initialising the inf. flow
    U = U_inf * np.ones_like(X) # U could just be one
    V = np.zeros_like(Y)
    
    # geometric panel , same as above
    dx = x_nodes[1:] - x_nodes[:-1]
    dy = y_nodes[1:] - y_nodes[:-1]
    panel_length = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx)
    
    costhe = np.cos(theta)
    sinthe = np.sin(theta)
     
    for j in range(N): # over all panels
        
        dx_grid = X - x_nodes[j] # move origin to panel looked at
        dy_grid = Y - y_nodes[j]
        
        # transforming to local panel coordinates so panel lies horizontal on x-axis
        x_loc = dx_grid * costhe[j] + dy_grid * sinthe[j]
        y_loc = -dx_grid * sinthe[j] + dy_grid * costhe[j]
        
        # calculating distance point to panel
        r1_sq = x_loc**2 + y_loc**2 # startpoint
        r2_sq = (x_loc - panel_length[j])**2 + y_loc**2 # endpoint
        
        # avoid division by zero
        r1_sq[r1_sq < 1e-10] = 1e-10
        r2_sq[r2_sq < 1e-10] = 1e-10
        
        theta1 = np.arctan2(y_loc, x_loc) # angle point to panel
        theta2 = np.arctan2(y_loc, x_loc - panel_length[j])
        
        # geometric integral
        flog = 0.5 * np.log(r1_sq / r2_sq)
        ftan = theta2 - theta1
        
        # induced velocety and sum 
        u_loc = (q[j] / (2.0 * np.pi)) * flog + (gamma / (2.0 * np.pi)) * ftan
        v_loc = (q[j] / (2.0 * np.pi)) * ftan - (gamma / (2.0 * np.pi)) * flog
        
        # inverse transform
        U += u_loc * costhe[j] - v_loc * sinthe[j]
        V += u_loc * sinthe[j] + v_loc * costhe[j]

    # limit vortex to avoid crash
    v_limit = 5.0 * U_inf if 'U_inf' in locals() else 5.0 
    U = np.clip(U, -v_limit, v_limit)
    V = np.clip(V, -v_limit, v_limit)
         
    Velocity_Magnitude = np.sqrt(U**2 + V**2)
    
    return X, Y, U, V, Velocity_Magnitude

##################
# safe data
##################

def save_cost_history_to_csv(cost_history, filename="J_5.csv"):

    iterations = np.arange(len(cost_history))
    data = np.column_stack((iterations, cost_history))
    # save with Header
    np.savetxt(filename, data, delimiter=",", header="iteration,cost", comments="", fmt=["%d", "%.16f"])

def save_cp_to_csv(x_values, cp_values, filename="cp_distribution.csv"):

    data = np.column_stack((x_values, cp_values))
    np.savetxt(filename, data, delimiter=",", header="x_mid,cp", comments="", fmt="%.6f")

##################
# Execution
##################
# starting conditions
v_start = np.full(32,0.00000001) 
start_length = np.linalg.norm(v_start)
v_start = v_start * 1 / start_length
lamb_0_start = 1.0
lamb_c = get_angles(v_start)
lamb_start = np.append(lamb_c, lamb_0_start)

# start optimizer 
opt = nlopt.opt(nlopt.LD_LBFGS, 32) # LD->Local,Gradient based 
opt.set_min_objective(myfunc) # function to be optimised
opt.set_xtol_rel(1e-7)   # ratio dx/x
opt.set_initial_step(0.0000005)   # dos not work
x_opt = opt.optimize(lamb_start)
minf = opt.last_optimum_value()

# prepare data
v_opt = x_opt[:-1]
lamb_0_opt = x_opt[-1]
x_opt_normalized = get_vector(v_opt) / (np.linalg.norm(get_vector(v_opt)) + 1e-12)
x_final = x_opt_normalized * lamb_0_opt
norm_31 = np.linalg.norm(x_final[:31])

#execute postprocessing
geometrie_pfad = 'geometrie.csv' 
anstellwinkel = 5.0 # !!! change AoA !!! ------------------------------------------------------------------
U_inf = 1 # just a dummy here
x_mid, y_mid, cp_verteilung, ca, cw, cm = calculate_postprocessing(geometrie_pfad, x_final, anstellwinkel) 
X_grid, Y_grid, U_grid, V_grid, V_mag = calculate_flow_field(
    geometrie_pfad, x_final, anstellwinkel, 
    x_bounds=(-5, 2), y_bounds=(-1, 1), resolution=500, U_inf = 1
)
# save data
# save_cost_history_to_csv(cost_history, filename="J_5.csv")
# save_cp_to_csv(x_mid, cp_verteilung, filename="cp_distribution_5.csv")

# optimisation results 
print("\n--- ERGEBNISSE ---")
print("function value      ", minf)
print(" lamb_0:", lamb_0_opt)
print("Error (Ax-b) Quantum Optimizer:", np.linalg.norm(A @ x_final - b))
print("Vortex VQA:",x_final[31])
plt.figure(figsize=(8, 5))
plt.plot(cost_history, marker='.', linestyle='-', color='b')
plt.title("convergence")
plt.xlabel("Iterations")
plt.ylabel("cost")
plt.yscale('log')
plt.grid(True)
plt.show()

# post processing results
print("\n--- AERODYNAMIC COEFFICIENTS (PYTHON POSTPROCESSING) ---")
print(f"Lift Coefficient CA : {ca:.5f}")
print(f"Drag Coefficient CW: {cw:.5f}")
print(f"Moment Coefficient CM  : {cm:.5f}")

# --- Plot ---
plt.figure(figsize=(15, 5))

#Plot 1: 
plt.subplot(1, 2, 1)
df_g = pd.read_csv(geometrie_pfad)
plt.plot(df_g['x'], df_g['y'], color='black', marker='.', linestyle='-')
plt.title(" profile geometry")
plt.axis('equal')
plt.grid(True)

#Plot 2: 
plt.subplot(1, 2, 2)
plt.plot(x_mid, cp_verteilung, color='red', marker='.', linestyle='-')
plt.gca().invert_yaxis() 
plt.title("$C_p$")
plt.xlabel("x/c")
plt.ylabel("$C_p$")
plt.grid(True)
plt.tight_layout()
plt.show()

#Plot 3: 
#plt.subplot(1, 3, 3)
v_min_global = 0.0  
v_max_global = 1.8  
globale_norm = mcolors.Normalize(vmin=v_min_global, vmax=v_max_global)
plt.figure(figsize=(6, 5))
# rotate profile for alpha
alpha_rad = np.radians(anstellwinkel)
x_rot = df_g['x'] * np.cos(alpha_rad) + df_g['y'] * np.sin(alpha_rad)
y_rot = -df_g['x'] * np.sin(alpha_rad) + df_g['y'] * np.cos(alpha_rad)
plt.fill(x_rot, y_rot, color='gray', zorder=2)
# starting point 
start_y = np.linspace(-0.9, 0.9, 40) 
start_x = np.full_like(start_y, -4.9)
start_punkte = np.column_stack((start_x, start_y))

strm = plt.streamplot(
    X_grid, Y_grid, U_grid, V_grid, 
    color=V_mag, 
    cmap='jet', 
    norm=globale_norm,
    start_points=start_punkte, 
    density=5.0,                  
    broken_streamlines=False,     
    arrowsize=0.5,
    linewidth=0.8,
    zorder=1
)
#plt.colorbar(strm.lines)#, label='velocety $|V|$')
#plt.title("flow field")
#plt.xlabel("x")
#plt.ylabel("y")
plt.gca().set_aspect('equal', adjustable='box')
plt.xlim(-2.0, 2.0)
plt.ylim(-1.0, 1.0)
#plt.tight_layout()
plt.axis('off')
plt.savefig("streamline_0.png", dpi=300, bbox_inches="tight", pad_inches=0)
#plt.close()
plt.show()