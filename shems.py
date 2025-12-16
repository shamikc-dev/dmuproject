import numpy as np
import random

SoC_bins = np.linspace(0, 1, 11)        # 10 bins
E_HVAC_bins = np.linspace(0, 4, 3)      # 2 bins
E_appl_bins = np.linspace(0, 4, 11)      # 4 bins
T_in_bins = np.linspace(15, 30, 11)      # 5 bins
T_out_bins = np.linspace(-10, 40, 21)   # 10 bins
c_up_bins = np.linspace(0, 40, 11)       # 5 bins
c_down_bins = np.linspace(0, 40, 11)     # 5 bins
tau_bins = np.linspace(0, 24, 13)        # 6 bins

ess_charge_actions = [-1, 0, 1]         # discharge, idle, charge
hvac_mode_actions = [-1, 0, 1]          # cool, idle, heat

actions = [(e, h) for e in ess_charge_actions for h in hvac_mode_actions]

T_STAR = 22.0           # comfort temperature (degC)
COST_MAX = 5.0          # max plausible cost per timestep ($)
DELTA_SOC_MAX = 0.2     # max plausible SoC change per timestep (fraction)
E_APPL_MAX = 4.0        # max appliance power (kW)

W_COMFORT       = 8.
W_HVAC          = 8.
W_TEMP_SWING    = 1.0
W_COST          = 0.1
W_BATTERY_BAND  = 1.5
W_SOC_SURVIVAL  = 8.
W_APPL_SMOOTH   = 0.2

W_TOTAL = W_COMFORT + W_TEMP_SWING + W_COST + W_BATTERY_BAND + W_SOC_SURVIVAL + W_APPL_SMOOTH

def bin_space(s):
    SoC, E_HVAC, E_appl, T_in, T_out, c_up, c_down, tau = s
    SoC_d = np.digitize(SoC, SoC_bins) - 1
    E_HVAC_d = E_HVAC // 4
    E_appl_d = np.digitize(E_appl, E_appl_bins) - 1
    T_in_d = np.digitize(T_in, T_in_bins) -1
    T_out_d = np.digitize(T_out, T_out_bins) - 1
    c_up_d = np.digitize(c_up, c_up_bins) - 1
    c_down_d = np.digitize(c_down, c_down_bins) - 1
    tau_d = np.digitize(tau, tau_bins, right=True)
    # Keep discrete state as a tuple
    return (SoC_d, E_HVAC_d, E_appl_d, T_in_d, T_out_d, c_up_d, c_down_d, tau_d)

def bin_to_value(state_bin):
   
    SoC_d, E_HVAC_d, E_appl_d, T_in_d, T_out_d, c_up_d, c_down_d, tau_d = state_bin

    def interp(bin_array, idx):
        if idx >= len(bin_array)-1:
            return bin_array[-1]
        return 0.5 * (bin_array[idx] + bin_array[idx+1])
    
    SoC     = interp(SoC_bins, SoC_d)
    E_HVAC  = E_HVAC_bins[E_HVAC_d]
    E_appl  = interp(E_appl_bins, E_appl_d)
    T_in    = interp(T_in_bins, T_in_d)
    T_out   = interp(T_out_bins, T_out_d)
    c_up    = interp(c_up_bins, c_up_d)
    c_down  = interp(c_down_bins, c_down_d)
    tau     = tau_bins[tau_d]
    
    return (SoC, E_HVAC, E_appl, T_in, T_out, c_up, c_down, tau)

# yields next state (simulation)
def transition(s, a):
    soc, _, appl_demand, temp_in, temp_out, _, _, tau = bin_to_value(s)
    a_ess, a_hvac = a

    #SoC
    E_max = 13.5
    eta_ch, eta_dis = 0.95, 0.90
    dt = 4.0

    if abs(a_ess) < 1e-6:
        soc_next = soc
    else:
        P_ess = a_ess * 2.0  # kW

        E = soc * E_max

        if P_ess >= 0:
            E_next = E + P_ess * eta_ch * dt
        else:
            E_next = E + P_ess / eta_dis * dt

        E_next = np.clip(E_next, 0, E_max)
        soc_next = E_next / E_max

    # HVAC
    hvac_demand_next = np.abs(a_hvac) * 4
    
    # Appliances
    lambda_appl = 1.2
    appl_demand_next = 0.7*appl_demand + 0.3*lambda_appl + np.random.normal(0, 0.25)
    appl_demand_next = np.clip(appl_demand_next, 0, 4)
    # convert action scale: each a_ess unit = 4 kW

    # Outdoor temp
    mu = 2
    alpha = 0.8
    temp_out_next = alpha* temp_out + (1 - alpha) * mu + np.random.normal(0, 1.5)

    # Indoor temp
    C, U, kappa = 3.0, 1.0, 8.
    temp_in_next = temp_in \
    + ( -U*(temp_in - temp_out_next) ) / C \
    + (kappa * hvac_demand_next * a_hvac) / C \
    + np.random.normal(0, 0.1)

    # Energy prices
    def next_price(mu_ln):
        if np.random.rand() < 0.05:
            return 1.5 * np.random.lognormal(mu_ln, 0.3)
        else:
            return np.random.lognormal(mu_ln, 0.3)

    upreg_price_next = next_price(np.log(25))
    downreg_price_next = next_price(np.log(15))

    # Time of day
    tau_next = (tau + 4) % 24

    return bin_space((soc_next, hvac_demand_next, appl_demand_next, temp_in_next, temp_out_next, upreg_price_next, downreg_price_next, tau_next))

# rewards action and next_state
def reward(s, a, s_next):
    SoC, E_HVAC, E_appl, T_in, T_out, c_up, c_down, tau = s
    SoC2, E_HVAC2, E_appl2, T_in2, T_out2, c_up2, c_down2, tau2 = s_next

    dev = abs(T_in2 - T_STAR)
    comfort_term = np.tanh(dev)

    temp_improvement = max(0, abs(T_in - T_STAR) - abs(T_in2 - T_STAR))
    hvac_usage_term = -1. * np.tanh(temp_improvement)

    swing = abs(T_in2 - T_in)
    swing_term = np.tanh(swing)

    net_power = (E_HVAC2 + E_appl2)
    if net_power >= 0:
        cost_val = net_power * c_up2
    else:
        # selling: reward is proportional to price_sell * magnitude; convert to 'negative cost'
        cost_val = - (abs(net_power) * c_down2)

    cost_mag = max(cost_val, 0.0)  # ignore revenue for 'penalty' side
    cost_term = np.tanh(cost_mag / 40)

    # SoC band stabilization
    SOC_LOW  = 0.45
    SOC_HIGH = 0.55
    SoC_target = (SOC_LOW + SOC_HIGH)/2

    band_penalty = abs(SoC2 - SoC_target) / SoC_target
    battery_band_term = np.tanh(band_penalty)

    # massive penalty for nearly empty battery
    soc_survival = np.exp(-5 * SoC2)

    # Energy swing (punishes drastic change in power usage)
    appl_change = abs(E_appl2 - E_appl) / E_APPL_MAX
    hvac_change = abs(E_HVAC2 - E_HVAC) / E_APPL_MAX
    appl_term = np.tanh(appl_change + hvac_change)

    total_penalty = (
        W_COMFORT * comfort_term
        + W_HVAC * hvac_usage_term
        + W_TEMP_SWING * swing_term
        + W_COST * cost_term
        + W_BATTERY_BAND * battery_band_term
        + W_SOC_SURVIVAL * soc_survival
        + W_APPL_SMOOTH * appl_term
    )

    reward = - total_penalty / W_TOTAL
    return float(np.clip(reward, -1.0, 0.0))

# find highest value from state
def fsss_val(state, actions, depth, gamma, C):
    if depth == 0: 
        return 0

    q_values = {}
    for a in actions:
        total = 0.0
        for _ in range(C):
            s_next = transition(state, a)
            total += reward(state, a, s_next) + gamma * fsss_val(s_next, actions, depth - 1, gamma, C)
        q_values[a] = np.true_divide(total, C)

    best_action = max(q_values, key=q_values.get)
    return q_values[best_action]

# find best action from state
def fsss_action(state, actions, depth, gamma, C):
    if depth == 0: 
        return 0

    q_values = {}
    for a in actions:
        total = 0.0
        for _ in range(C):
            s_next = transition(state, a)
            total += reward(state, a, s_next) + gamma * fsss_val(s_next, actions, depth - 1, gamma, C)
        q_values[a] = np.true_divide(total, C)

    best_action = max(q_values, key=q_values.get)
    return best_action

# find policy of actions from state
def fsss_policy(start_state, actions, steps, depth = 1, gamma = 0.9, C = 10):

    state = start_state
    policy = []

    for _ in range(steps):
        a = fsss_action(state, actions, depth, gamma, C)
        print(fsss_val(state, actions, depth, gamma, C))
        policy.append(a)

        state = transition(state, a)
        print(bin_to_value(state))
    
    return policy

# try with FSSS
state = (8,0,0,8,4,0,0,0)
print(bin_to_value(state))
print(fsss_policy(state, actions, steps = 5, depth = 3, C=5))

# try with random policy
state = (8,0,0,8,4,0,0,0)
print(bin_to_value(state))
actions = []
for _ in range(5):
    a = random.choice([-1, 0, 1]), random.choice([-1, 0, 1])
    actions.append(a)
    next_state = transition(state, a)
    print(reward(state, a, next_state))
    state = next_state
print(actions)