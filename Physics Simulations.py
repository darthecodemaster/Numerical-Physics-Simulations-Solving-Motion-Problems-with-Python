# %% [markdown]
# # Numerical Solutions to Physical Problems
# 
# This notebook demonstrates numerical solutions to simple physical problems using Python and matplotlib for visualization.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import matplotlib.animation as animation
from IPython.display import HTML

plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams['figure.dpi'] = 100

# %% [markdown]
# ## 1. Projectile Motion
# 
# We'll simulate projectile motion with and without air resistance.

# %%
class Projectile:
    def __init__(self, v0, angle, mass=1.0, drag_coeff=0.0, area=0.01, rho=1.225, g=9.81):
        """
        Initialize projectile parameters
        
        Parameters:
        v0: initial velocity (m/s)
        angle: launch angle (degrees)
        mass: mass of projectile (kg)
        drag_coeff: drag coefficient
        area: cross-sectional area (m²)
        rho: air density (kg/m³)
        g: gravitational acceleration (m/s²)
        """
        self.v0 = v0
        self.angle = np.radians(angle)
        self.mass = mass
        self.drag_coeff = drag_coeff
        self.area = area
        self.rho = rho
        self.g = g
        
    def motion_without_drag(self, t):
        """Analytical solution for projectile motion without air resistance"""
        x = self.v0 * np.cos(self.angle) * t
        y = self.v0 * np.sin(self.angle) * t - 0.5 * self.g * t**2
        return x, y
    
    def equations_with_drag(self, t, state):
        """Differential equations for projectile motion with air resistance"""
        x, y, vx, vy = state
        
        # Velocity magnitude
        v = np.sqrt(vx**2 + vy**2)
        
        # Drag force
        if v > 0:
            drag_force = 0.5 * self.rho * self.drag_coeff * self.area * v**2
            drag_x = -drag_force * (vx / v)
            drag_y = -drag_force * (vy / v)
        else:
            drag_x, drag_y = 0, 0
        
        # Equations of motion
        dxdt = vx
        dydt = vy
        dvxdt = drag_x / self.mass
        dvydt = -self.g + drag_y / self.mass
        
        return [dxdt, dydt, dvxdt, dvydt]

# %%
# Create projectile instances
projectile_no_drag = Projectile(v0=50, angle=45)
projectile_with_drag = Projectile(v0=50, angle=45, drag_coeff=0.47, mass=0.1, area=0.01)

# Time array for no drag case
t_max_no_drag = 2 * projectile_no_drag.v0 * np.sin(projectile_no_drag.angle) / projectile_no_drag.g
t_no_drag = np.linspace(0, t_max_no_drag, 100)
x_no_drag, y_no_drag = projectile_no_drag.motion_without_drag(t_no_drag)

# Numerical solution for drag case
t_span_drag = (0, 10)
t_eval_drag = np.linspace(0, 10, 1000)
initial_state = [0, 0, 
                 projectile_with_drag.v0 * np.cos(projectile_with_drag.angle),
                 projectile_with_drag.v0 * np.sin(projectile_with_drag.angle)]

solution = solve_ivp(projectile_with_drag.equations_with_drag, t_span_drag, 
                     initial_state, t_eval=t_eval_drag, method='RK45')

x_drag, y_drag = solution.y[0], solution.y[1]

# Find when projectile hits ground for drag case
ground_hit_idx = np.where(y_drag >= 0)[0][-1]
x_drag = x_drag[:ground_hit_idx+1]
y_drag = y_drag[:ground_hit_idx+1]

# %%
# Plot comparison
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(x_no_drag, y_no_drag, 'b-', linewidth=2, label='No Air Resistance')
plt.plot(x_drag, y_drag, 'r-', linewidth=2, label='With Air Resistance')
plt.xlabel('Horizontal Distance (m)')
plt.ylabel('Height (m)')
plt.title('Projectile Trajectories')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
plt.plot(t_no_drag, y_no_drag, 'b-', linewidth=2, label='No Air Resistance')
plt.plot(t_eval_drag[:len(y_drag)], y_drag, 'r-', linewidth=2, label='With Air Resistance')
plt.xlabel('Time (s)')
plt.ylabel('Height (m)')
plt.title('Height vs Time')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
vel_no_drag = np.sqrt((projectile_no_drag.v0 * np.cos(projectile_no_drag.angle))**2 + 
                      (projectile_no_drag.v0 * np.sin(projectile_no_drag.angle) - projectile_no_drag.g * t_no_drag)**2)
vel_drag = np.sqrt(solution.y[2][:len(y_drag)]**2 + solution.y[3][:len(y_drag)]**2)
plt.plot(t_no_drag, vel_no_drag, 'b-', linewidth=2, label='No Air Resistance')
plt.plot(t_eval_drag[:len(y_drag)], vel_drag, 'r-', linewidth=2, label='With Air Resistance')
plt.xlabel('Time (s)')
plt.ylabel('Speed (m/s)')
plt.title('Speed vs Time')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 4)
range_no_drag = x_no_drag[-1]
range_drag = x_drag[-1]
efficiency = (range_drag / range_no_drag) * 100
labels = ['No Drag', 'With Drag']
ranges = [range_no_drag, range_drag]
colors = ['blue', 'red']
plt.bar(labels, ranges, color=colors, alpha=0.7)
plt.ylabel('Range (m)')
plt.title(f'Range Comparison\nEfficiency: {efficiency:.1f}%')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Simple Pendulum
# 
# Numerical solution for a simple pendulum using different integration methods.

# %%
class Pendulum:
    def __init__(self, length=1.0, g=9.81, damping=0.1):
        self.length = length
        self.g = g
        self.damping = damping
        
    def equations(self, t, state):
        """Differential equations for pendulum motion: d²θ/dt² + (g/L)sin(θ) = 0"""
        theta, omega = state
        dtheta_dt = omega
        domega_dt = -(self.g / self.length) * np.sin(theta) - self.damping * omega
        return [dtheta_dt, domega_dt]
    
    def small_angle_approx(self, t, theta0, omega0):
        """Analytical solution for small angles"""
        omega_n = np.sqrt(self.g / self.length)
        A = np.sqrt(theta0**2 + (omega0/omega_n)**2)
        phi = np.arctan2(theta0 * omega_n, omega0)
        return A * np.cos(omega_n * t - phi)

# %%
# Create pendulum and solve
pendulum = Pendulum(length=1.0, damping=0.05)

# Initial conditions: 45 degrees initial angle, zero initial velocity
theta0 = np.radians(45)
omega0 = 0
initial_state = [theta0, omega0]

# Time span
t_span = (0, 10)
t_eval = np.linspace(0, 10, 1000)

# Solve using different methods
methods = ['RK45', 'Radau', 'BDF']
solutions = {}

for method in methods:
    solutions[method] = solve_ivp(pendulum.equations, t_span, initial_state, 
                                 t_eval=t_eval, method=method)

# Small angle approximation
small_angle_sol = pendulum.small_angle_approx(t_eval, theta0, omega0)

# %%
# Plot pendulum results
plt.figure(figsize=(15, 10))

# Angle comparison
plt.subplot(2, 3, 1)
for method, sol in solutions.items():
    plt.plot(t_eval, np.degrees(sol.y[0]), label=method, linewidth=2)
plt.plot(t_eval, np.degrees(small_angle_sol), 'k--', label='Small Angle Approx.', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Angle (degrees)')
plt.title('Pendulum Angle vs Time')
plt.legend()
plt.grid(True, alpha=0.3)

# Phase portrait
plt.subplot(2, 3, 2)
for method, sol in solutions.items():
    plt.plot(np.degrees(sol.y[0]), np.degrees(sol.y[1]), label=method, linewidth=1)
plt.xlabel('Angle (degrees)')
plt.ylabel('Angular Velocity (degrees/s)')
plt.title('Phase Portrait')
plt.legend()
plt.grid(True, alpha=0.3)

# Energy analysis
plt.subplot(2, 3, 3)
method = 'RK45'  # Use one method for energy analysis
theta, omega = solutions[method].y
potential_energy = pendulum.g * pendulum.length * (1 - np.cos(theta))
kinetic_energy = 0.5 * (pendulum.length * omega)**2
total_energy = potential_energy + kinetic_energy

plt.plot(t_eval, potential_energy, 'g-', label='Potential Energy', linewidth=2)
plt.plot(t_eval, kinetic_energy, 'r-', label='Kinetic Energy', linewidth=2)
plt.plot(t_eval, total_energy, 'b-', label='Total Energy', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Energy (J)')
plt.title('Energy Conservation')
plt.legend()
plt.grid(True, alpha=0.3)

# Different initial angles
plt.subplot(2, 3, 4)
initial_angles = [15, 30, 45, 60, 90]  # degrees
for angle_deg in initial_angles:
    theta0 = np.radians(angle_deg)
    sol = solve_ivp(pendulum.equations, t_span, [theta0, omega0], 
                   t_eval=t_eval, method='RK45')
    plt.plot(t_eval, np.degrees(sol.y[0]), label=f'{angle_deg}°', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Angle (degrees)')
plt.title('Different Initial Angles')
plt.legend()
plt.grid(True, alpha=0.3)

# Period vs amplitude
plt.subplot(2, 3, 5)
amplitudes = np.arange(1, 90, 5)
periods = []
small_angle_period = 2 * np.pi * np.sqrt(pendulum.length / pendulum.g)

for amp in amplitudes:
    theta0 = np.radians(amp)
    sol = solve_ivp(pendulum.equations, (0, 10), [theta0, omega0], 
                   t_eval=np.linspace(0, 10, 1000), method='RK45')
    
    # Find period by detecting zero crossings
    theta = sol.y[0]
    t = sol.t
    zero_crossings = np.where(np.diff(np.sign(theta)))[0]
    if len(zero_crossings) >= 2:
        period = 2 * (t[zero_crossings[1]] - t[zero_crossings[0]])
        periods.append(period)

plt.plot(amplitudes[:len(periods)], periods, 'bo-', linewidth=2, label='Numerical')
plt.axhline(y=small_angle_period, color='r', linestyle='--', linewidth=2, 
           label=f'Small Angle: {small_angle_period:.3f}s')
plt.xlabel('Initial Angle (degrees)')
plt.ylabel('Period (s)')
plt.title('Period vs Amplitude')
plt.legend()
plt.grid(True, alpha=0.3)

# Damping comparison
plt.subplot(2, 3, 6)
damping_values = [0.0, 0.1, 0.5, 1.0]
for damping in damping_values:
    damped_pendulum = Pendulum(length=1.0, damping=damping)
    sol = solve_ivp(damped_pendulum.equations, t_span, [theta0, omega0], 
                   t_eval=t_eval, method='RK45')
    plt.plot(t_eval, np.degrees(sol.y[0]), label=f'ζ={damping}', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Angle (degrees)')
plt.title('Effect of Damping')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Spring-Mass System
# 
# Simulation of a simple harmonic oscillator with different damping conditions.

# %%
class SpringMass:
    def __init__(self, mass=1.0, k=10.0, damping=0.0):
        self.mass = mass
        self.k = k
        self.damping = damping
        
    def equations(self, t, state):
        """Differential equations: m*d²x/dt² + c*dx/dt + k*x = 0"""
        x, v = state
        dx_dt = v
        dv_dt = -(self.k / self.mass) * x - (self.damping / self.mass) * v
        return [dx_dt, dv_dt]
    
    def analytical_undamped(self, t, x0, v0):
        """Analytical solution for undamped case"""
        omega = np.sqrt(self.k / self.mass)
        A = np.sqrt(x0**2 + (v0/omega)**2)
        phi = np.arctan2(omega * x0, v0)
        return A * np.cos(omega * t - phi)

# %%
# Create spring-mass system
spring_mass = SpringMass(mass=1.0, k=10.0)

# Initial conditions
x0 = 1.0  # initial displacement
v0 = 0.0  # initial velocity
initial_state = [x0, v0]

# Time span
t_span = (0, 10)
t_eval = np.linspace(0, 10, 1000)

# Solve numerically
solution = solve_ivp(spring_mass.equations, t_span, initial_state, 
                    t_eval=t_eval, method='RK45')

# Analytical solution
analytical_sol = spring_mass.analytical_undamped(t_eval, x0, v0)

# %%
# Plot spring-mass results
plt.figure(figsize=(15, 10))

# Displacement comparison
plt.subplot(2, 3, 1)
plt.plot(t_eval, solution.y[0], 'b-', linewidth=2, label='Numerical')
plt.plot(t_eval, analytical_sol, 'r--', linewidth=2, label='Analytical')
plt.xlabel('Time (s)')
plt.ylabel('Displacement (m)')
plt.title('Spring-Mass System: Displacement')
plt.legend()
plt.grid(True, alpha=0.3)

# Phase portrait
plt.subplot(2, 3, 2)
plt.plot(solution.y[0], solution.y[1], 'b-', linewidth=2)
plt.xlabel('Displacement (m)')
plt.ylabel('Velocity (m/s)')
plt.title('Phase Portrait')
plt.grid(True, alpha=0.3)

# Different damping conditions
plt.subplot(2, 3, 3)
damping_values = [0.0, 0.5, 1.0, 2.0, 5.0]  # Underdamped, critically damped, overdamped
for damping in damping_values:
    damped_system = SpringMass(mass=1.0, k=10.0, damping=damping)
    sol = solve_ivp(damped_system.equations, t_span, initial_state, 
                   t_eval=t_eval, method='RK45')
    plt.plot(t_eval, sol.y[0], linewidth=2, label=f'c={damping}')
plt.xlabel('Time (s)')
plt.ylabel('Displacement (m)')
plt.title('Effect of Damping')
plt.legend()
plt.grid(True, alpha=0.3)

# Energy analysis
plt.subplot(2, 3, 4)
x, v = solution.y
potential_energy = 0.5 * spring_mass.k * x**2
kinetic_energy = 0.5 * spring_mass.mass * v**2
total_energy = potential_energy + kinetic_energy

plt.plot(t_eval, potential_energy, 'g-', label='Potential Energy', linewidth=2)
plt.plot(t_eval, kinetic_energy, 'r-', label='Kinetic Energy', linewidth=2)
plt.plot(t_eval, total_energy, 'b-', label='Total Energy', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Energy (J)')
plt.title('Energy Conservation')
plt.legend()
plt.grid(True, alpha=0.3)

# Different spring constants
plt.subplot(2, 3, 5)
k_values = [5, 10, 20, 50]
for k in k_values:
    system = SpringMass(mass=1.0, k=k)
    sol = solve_ivp(system.equations, t_span, initial_state, 
                   t_eval=t_eval, method='RK45')
    plt.plot(t_eval, sol.y[0], linewidth=2, label=f'k={k}')
plt.xlabel('Time (s)')
plt.ylabel('Displacement (m)')
plt.title('Effect of Spring Constant')
plt.legend()
plt.grid(True, alpha=0.3)

# Frequency response
plt.subplot(2, 3, 6)
natural_freq = np.sqrt(spring_mass.k / spring_mass.mass) / (2 * np.pi)
frequencies = np.linspace(0.1, 3, 50)
amplitudes = []

for freq in frequencies:
    # Forced oscillation (simplified)
    omega_drive = 2 * np.pi * freq
    # This is a simplified amplitude calculation
    amplitude = 1.0 / np.sqrt((spring_mass.k/spring_mass.mass - omega_drive**2)**2 + 
                             (spring_mass.damping * omega_drive / spring_mass.mass)**2)
    amplitudes.append(amplitude)

plt.plot(frequencies, amplitudes, 'b-', linewidth=2)
plt.axvline(x=natural_freq, color='r', linestyle='--', label=f'Natural freq: {natural_freq:.2f} Hz')
plt.xlabel('Driving Frequency (Hz)')
plt.ylabel('Amplitude (m)')
plt.title('Frequency Response')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Animation of Physical Systems
# 
# Let's create animations to visualize the motion.

# %%
# Create animation for pendulum
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Pendulum animation
pendulum_sol = solutions['RK45']
theta = pendulum_sol.y[0]
t_anim = pendulum_sol.t

# Set up pendulum plot
ax1.set_xlim(-1.5, 1.5)
ax1.set_ylim(-1.5, 1.5)
ax1.set_aspect('equal')
ax1.grid(True, alpha=0.3)
ax1.set_title('Pendulum Motion')

# Pendulum elements
rod, = ax1.plot([], [], 'b-', linewidth=3)
bob, = ax1.plot([], [], 'ro', markersize=15)
time_text = ax1.text(0.05, 0.9, '', transform=ax1.transAxes)

# Spring-mass animation
ax2.set_xlim(-1.5, 1.5)
ax2.set_ylim(-0.5, 0.5)
ax2.set_aspect('equal')
ax2.grid(True, alpha=0.3)
ax2.set_title('Spring-Mass System')

# Spring-mass elements
spring, = ax2.plot([], [], 'g-', linewidth=2)
mass, = ax2.plot([], [], 'bs', markersize=20)
wall = plt.Rectangle((-1.4, -0.1), 0.1, 0.2, fc='gray')
ax2.add_patch(wall)
time_text2 = ax2.text(0.05, 0.9, '', transform=ax2.transAxes)

def animate(frame):
    # Pendulum animation
    x_pend = pendulum.length * np.sin(theta[frame])
    y_pend = -pendulum.length * np.cos(theta[frame])
    
    rod.set_data([0, x_pend], [0, y_pend])
    bob.set_data([x_pend], [y_pend])
    time_text.set_text(f'Time: {t_anim[frame]:.2f}s\nAngle: {np.degrees(theta[frame]):.1f}°')
    
    # Spring-mass animation
    x_mass = solution.y[0][frame]
    spring.set_data([-1.4, x_mass], [0, 0])
    mass.set_data([x_mass], [0])
    time_text2.set_text(f'Time: {t_eval[frame]:.2f}s\nDisplacement: {x_mass:.2f}m')
    
    return rod, bob, spring, mass, time_text, time_text2

# Create animation
anim = animation.FuncAnimation(fig, animate, frames=min(200, len(t_anim)), 
                              interval=50, blit=True)

plt.tight_layout()
plt.show()

# %%
# Display the animation
HTML(anim.to_jshtml())

# %% [markdown]
# ## 5. Error Analysis
# 
# Let's analyze the numerical errors in our solutions.

# %%
# Error analysis for spring-mass system
plt.figure(figsize=(12, 8))

# Numerical error
numerical_error = np.abs(solution.y[0] - analytical_sol)

plt.subplot(2, 2, 1)
plt.semilogy(t_eval, numerical_error, 'r-', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Absolute Error (m)')
plt.title('Numerical Error (RK45 vs Analytical)')
plt.grid(True, alpha=0.3)

# Compare different integration methods
methods = ['RK45', 'RK23', 'DOP853']
errors = {}

for method in methods:
    sol = solve_ivp(spring_mass.equations, t_span, initial_state, 
                   t_eval=t_eval, method=method, rtol=1e-6)
    error = np.abs(sol.y[0] - analytical_sol)
    errors[method] = error

plt.subplot(2, 2, 2)
for method, error in errors.items():
    plt.semilogy(t_eval, error, linewidth=2, label=method)
plt.xlabel('Time (s)')
plt.ylabel('Absolute Error (m)')
plt.title('Error Comparison: Different Methods')
plt.legend()
plt.grid(True, alpha=0.3)

# Energy conservation error
energy_error = np.abs(total_energy - total_energy[0]) / total_energy[0]

plt.subplot(2, 2, 3)
plt.semilogy(t_eval, energy_error, 'purple', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Relative Energy Error')
plt.title('Energy Conservation Error')
plt.grid(True, alpha=0.3)

# Step size analysis
step_sizes = [0.1, 0.05, 0.01, 0.005]
final_errors = []

for dt in step_sizes:
    t_fine = np.arange(0, 10, dt)
    sol = solve_ivp(spring_mass.equations, t_span, initial_state, 
                   t_eval=t_fine, method='RK45')
    analytical_fine = spring_mass.analytical_undamped(t_fine, x0, v0)
    final_error = np.abs(sol.y[0][-1] - analytical_fine[-1])
    final_errors.append(final_error)

plt.subplot(2, 2, 4)
plt.loglog(step_sizes, final_errors, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Step Size (s)')
plt.ylabel('Final Position Error (m)')
plt.title('Convergence Analysis')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Summary
# 
# This notebook demonstrates:
# 
# 1. **Projectile Motion**: Comparison with and without air resistance, showing significant range reduction due to drag
# 2. **Pendulum Motion**: Numerical solution of nonlinear differential equations, comparison with small-angle approximation
# 3. **Spring-Mass System**: Harmonic oscillator with various damping conditions and frequency response
# 4. **Visualizations**: Static plots and animations to understand the physical behavior
# 5. **Error Analysis**: Numerical accuracy and convergence studies
# 
# Key insights:
# - Numerical methods provide accurate solutions for complex physical systems
# - Air resistance significantly affects projectile range and trajectory
# - Pendulum period increases with amplitude for large angles
# - Different integration methods offer trade-offs between accuracy and computational cost
# - Energy conservation provides a good check for numerical accuracy