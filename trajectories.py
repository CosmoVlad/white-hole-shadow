import numpy as np

def compute_infalling_particle(r0, t0, steps=1000):
    """
    Simulates a dummy infalling particle trajectory.
    
    Args:
        r0 (float): Initial radial coordinate.
        t0 (float): Initial time coordinate.
        steps (int, optional): Number of discrete steps. Defaults to 1000.
        
    Returns:
        tuple: Generated arrays (t, r, theta, phi) representing the particle path.
    """
    t = np.linspace(t0, t0 + 20.0, steps)  
    r = np.linspace(r0, 0.01, steps)     
    theta = np.linspace(np.pi/2, np.pi/4, steps)
    phi = np.full(steps, 0.0)
    
    return t, r, theta, phi

def compute_starburst_trajectories(r0=6.0, iota=0.2, num_rays=150, lambda_max=25.0):
    """
    Generates a burst of straight-line rays from an observer at r0 with a given inclination.
    
    Args:
        r0 (float, optional): Radial position of the observer. Defaults to 6.0.
        iota (float, optional): Inclination angle from the polar axis. Defaults to 0.2.
        num_rays (int, optional): The number of isotropic rays to generate. Defaults to 150.
        lambda_max (float, optional): Maximum affine parameter limit for the rays. Defaults to 25.0.
        
    Returns:
        list of tuple: A list of (t, r, theta) traces mapping each calculated ray.
    """
    x0 = r0 * np.cos(iota)
    y0 = 0.0
    z0 = r0 * np.sin(iota)
    
    trajectories = []
    
    z_rand = np.random.uniform(-1, 1, num_rays)
    theta_z = np.arccos(z_rand)
    gamma = np.random.uniform(0, 2*np.pi, num_rays)
    
    for i in range(num_rays):
        nx = np.sin(theta_z[i]) * np.cos(gamma[i])
        ny = np.sin(theta_z[i]) * np.sin(gamma[i])
        nz = np.cos(theta_z[i])
        
        b = 2 * (x0 * nx + z0 * nz)
        c = r0**2 - 4.0
        delta = b**2 - 4 * c
        
        lamb_start = -lambda_max
        lamb_end = lambda_max
        
        if delta >= 0:
            lamb1 = (-b - np.sqrt(delta)) / 2.0
            lamb2 = (-b + np.sqrt(delta)) / 2.0
            
            if b < 0 and lamb1 > 0:
                lamb_end = lamb1 - 1e-4
                lamb_start = -lambda_max
            elif b > 0 and lamb2 < 0:
                lamb_start = lamb2 + 1e-4
                lamb_end = lambda_max
                
        lamb = np.linspace(lamb_start, lamb_end, 1500)
        
        x_ray = x0 + lamb * nx
        y_ray = lamb * ny
        z_ray = z0 + lamb * nz
        
        r_ray = np.sqrt(x_ray**2 + y_ray**2 + z_ray**2)
        r_ray = np.maximum(r_ray, 2.0001)
        
        theta_ray = np.arccos(np.clip(z_ray / r_ray, -1.0, 1.0))
        t_ray = lamb / (1.0 - 2.0 / r_ray)
        t_ray = np.clip(t_ray, -100.0, 100.0)
        
        trajectories.append((t_ray, r_ray, theta_ray))
        
    return trajectories