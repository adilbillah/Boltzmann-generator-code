import math
from scipy import special
import numpy as np
import matplotlib.pyplot as plt
import scipy
import seaborn as sns
import seaborn_image as isns
import imageio
from contextlib import contextmanager
import pyemma
import torch



    

def double_energy(x, y):
    """defines the potential energy of a double well"""
    a = 1
    b = 6
    c = 1
    d = 1
    return ((0.25 * a * x**4) - (0.5 * b * x**2) + (c* x) + (0.5*d*y**2))

def mueller_energy(x,y):
    """defined the mueller potential but doesn't work for some reason"""
    a = [-1,-1,-6.5,0.7]
    b = [0,0,11,0.6]
    c = [-10,-10,-6.5,0.7]
    aa = [-200,-100,-170,15]
    x_i = [1, 0, -0.5, -1]
    y_i = [0, 0.5, 1.5, 1]
    total = 0
    alpha = 0.1
    for i in range(4):
        val = (a[i] * ((x-x_i[i])**2)) + (b[i] * ((x-x_i[i])*(y-y_i[i]))) + (c[i] * ((y-y_i[i])**2))
        exp = np.exp(val)
        total += aa[i]* exp * alpha
    return total

def dimer_energy(x):
    """calculating the dimer potential, here x is a list or array of n variables with the
    position of each particle in 2d"""
    sigma = 1.1
    eps = 1
    k_d = 20
    d_0 = 1.5
    a = 25
    b = 10
    c = -0.5
    slope = -1
    l_box = 3
    k_box = 100
    d = np.linalg.norm(x[0] - x[1])
    term_1 = 0
    term_1 += (k_d * (x[0,0] + x[1,0])**2) + (k_d * x[0,1]**2) + (k_d * x[1,1]**2)
    #term_1 +=  -0.5*b * (d-d_0)**2 + c * (d-d_0)**4 + 0.25*a*(d-d_0)**4
    term_1 += slope* (2* (d-d_0)) - a * (2* (d-d_0))**2 + b * (2* (d-d_0))**4
    d_plus = x - l_box
    d_minus = -x - l_box
    term_2 = np.sum((np.heaviside(d_plus, 0.5)*(d_plus**2)) + (np.heaviside(d_minus, 0.5)*(d_minus**2)))
    term_2 *= k_box

    distances = scipy.spatial.distance.pdist(x)
    distances[0] = np.inf
    term_3 = np.sum((sigma/distances)**12)
    term_3 *= eps

    return term_1 + term_2 + term_3

class PCA():

    def __init__(self, k):
        self.k = k
        self.U = None
        self.Lambda = None
    
    def get_PCA_matrix(self, value):
        """
        param value: The tensor to be whitened
        return: the whitened tensor
        """
        rotated_value = torch.transpose(value, 0, 1)
        #zero_mean_value = value
        # getting the mean values for each of the vectors
        mean_value = torch.mean(rotated_value, dim=1)
        # repeating each value and then transposing it
        mean_value = mean_value.repeat(torch.Tensor.size(rotated_value, dim=1), 1)
        mean_value = torch.transpose(mean_value, 0, 1)
        # subtracting each vector component by its mean to make all the vectors to have a mean of zero
        zero_mean_value = rotated_value - mean_value
        # squaring each value in the vector and dividing by length of the vector
        sigma = torch.matmul(zero_mean_value, torch.transpose(zero_mean_value, 0, 1))
        sigma = sigma / torch.Tensor.size(value, dim=1)
        # do singular value decomposition of the resulting matrix sigma (U will have the eigen vectors and Lambda will
        # have the corresponding eigen values
        self.U, self.Lambda, V = torch.svd(sigma)
        self.U.to(value.device)
        self.Lambda.to(value.device)
        # whitened the value and reduced it to dimension (n - k)
    
    def whiten(self, value, just_rot=False):
        rotated_value = torch.transpose(value, 0, 1)
        # whitened the value and reduced it to dimension (n - k)
        n = torch.Tensor.size(value, dim=1) - self.k
        whitened_value = torch.matmul(torch.transpose(self.U[:,:n], 0, 1), rotated_value)
        if not just_rot:
            whitened_value = torch.matmul(torch.diag(1 / torch.sqrt(self.Lambda))[:n,:n], whitened_value)
        return torch.transpose(whitened_value, 0 ,1)
    
    def unwhiten(self, value, just_rot=False):
        """
        param value: the whitened value
        return: The inverse of the whitening
        """
        # getting the size of the value
        rotated_value = torch.transpose(value, 0, 1)
        size_1 = torch.Tensor.size(rotated_value, dim=0)
        size_2 = torch.Tensor.size(rotated_value, dim=1)
        # adding the extra dimension which the original vector was reduced from
        zeros = torch.zeros(size_1 + self.k, size_2, device = value.device)
        zeros[:size_1, :size_2] = rotated_value
        # doing the inverse calculations
        if not just_rot:
            result = torch.matmul(torch.sqrt(torch.diag(self.Lambda)), zeros)
            result = torch.matmul(self.U, result)
        else:
            result = torch.matmul(self.U, zeros)
        return torch.transpose(result, 0, 1)


def plot_heat(n,m, f, lim1 = -4, lim2 = 4,lim3 = -4, lim4= 4):
    """gives an array with values that can be used to plot the heat map of the
    function f, limits can also be set"""
    # setting the vals of x and y based on the limits
    x = np.linspace(lim1,lim2,n)
    y = np.linspace(lim3,lim4,m)
    # setting an empty array
    vals = np.zeros((m,n))
    for i in range(n):
        for j in range(m):
            # going through each zero and replacing it with the value from the function
            vals[j,i] = f(x[i],y[j])
    # making into np array
    vals = np.flip(vals, axis = 0)
    return vals
def w(d, d_0, K):
    #K = 500
    return (K/2)*(d - d_0)**2

def run_MC(start,f,n, whitener, step_size = 0.1, K=0, d_0=0):
    """runs the Monte carlo simulation
    start is the starting position, f is the function and n i the number of steps
    step_size is the step size which is set to zero by default"""
    all_positions = [start]
    count2 = 0
    # doing the monte carlo i guess
    for i in range(n):
        # getting random numbers
        random1 = int((np.random.randint(2) * 2)) -1.0
        random2 = int((np.random.randint(2) * 2)) - 1.0
        # with the random numbers i will get the temporary new pos
        new_pos = all_positions[-1] + np.array([step_size * random1 * np.random.randn(), step_size * random2 * np.random.randn()])
        # calculate potentials
        d = 0
        if whitener is not None:
            d = whitener.whiten(torch.from_numpy(np.array([all_positions[-1]])), just_rot = True)[:,0]
        current_potential = f(all_positions[-1][0], all_positions[-1][1]) + w(d=d, K=K, d_0 = d_0)
        if whitener is not None:
            d = whitener.whiten(torch.from_numpy(np.array([new_pos])), just_rot = True)[:,0]
        new_potential = f(new_pos[0], new_pos[1]) + w(d=d, K=K, d_0 = d_0)

        # use the monte carlo conditions to see if the new pos is good or bad
        if new_potential < current_potential:
            all_positions.append(new_pos)
        else:
            # even if it is bad we can still allow it isn't that crazy depending if it is not too bad
            R = np.random.uniform()
            pot_dif = new_potential - current_potential
            #print(pot_dif)
            if np.exp(-1* pot_dif) > R:
                all_positions.append(new_pos)
                count2 += 1
            else:
                all_positions.append(all_positions[-1])

    all_positions = np.array(all_positions)
    #print(f"the percent of runs going to higher pot:{(count2/n)*100:2f}%")
    return all_positions

def get_particles():
    # setting the particles
    vals = []
    # settin the grid for the particles
    x = np.linspace(-3,3,7)
    y = np.linspace(-3,3,7)
    x = np.round(x, decimals = 2)
    y = np.round(y, decimals = 2)
    for i in range(7):
        for j in range(7):
            # leaving gaps for the dimer particles
            if (int(x[i]) != 0 or int(y[j]) != 0) and (int(x[i]) != -1 or int(y[j]) != 0) and (int(x[i]) != 1 or int(y[j]) != 0):
                vals.append(np.array([x[i],y[j]]))
    particles = [np.array([0.4,0]),np.array([-0.4,0])]
    for i in range(36):
        # randomly picking the 36 particles positions to use
        randomnum = np.random.randint(len(vals))
        particles.append(vals.pop(randomnum))
    return np.array(particles)

def run_MC_dimer(f,n,particles,step_size = 0.1, g = None, d_0 = None, K = None, T = 1):
    # setting space for positions of the particles
    all_positions = np.zeros(shape=(n + 1,len(particles),2))
    zeros = np.zeros(shape=(n + 1,len(particles),2))
    # setting space for incrememnt movment of particles
    pos_inc = np.random.randn(n* len(particles),2)*step_size * 0.05
    # getting all the R values for the run
    R = np.random.rand(n * len(particles))
    # fixing the first positon of the particle
    all_positions[0] = particles
    # setting a value for the current potential
    current_potential = None
    zero = np.zeros(2)
    count = 0
    for i in range(n):
        # setting a list of index values
        val = [i for i in range(len(particles))]
        while len(val) != 0:
            # getting a random index of particles
            idx = np.random.randint(0, len(val))
            index = val.pop(idx)
            # moving the particle with that index the amount in pos_inc
            zeros[i,index] = pos_inc[count]
            new_pos = all_positions[i] + zeros[i]
            # getting the value for new potential and current potential
            if current_potential is None:
                if g is None:
                    current_potential = f(all_positions[i])
                    new_potential = f(new_pos)
                else:
                    d = np.linalg.norm(all_positions[i][0] - all_positions[i][1])
                    current_potential = f(all_positions[i]) + g(d,d_0, K)
                    d = np.linalg.norm(new_pos[0] - new_pos[1])
                    new_potential = f(new_pos) + g(d,d_0, K)
            else:
                if g is None:
                    new_potential = f(new_pos)
                else:
                    d = np.linalg.norm(new_pos[0] - new_pos[1])
                    new_potential = f(new_pos) + g(d,d_0, K)
            # applying the Metropolis algorithm
            if new_potential < current_potential:
                #all_positions[i + 1] = new_pos
                current_potential = new_potential
            else:
                # even if it is bad we can still allow it isn't that crazy depending if it is not too bad
                pot_dif = (new_potential - current_potential)/T
                if np.exp(-1* pot_dif) > R[i]:
                    #all_positions[i + 1] = new_pos
                    current_potential = new_potential
                else:
                    # if the move is rejected we then reset the zero value so when we update the position 
                    # it doesn't add a movement to that particle
                    zeros[i, index] = zero
            count+=1
        all_positions[i + 1] = all_positions[i] + zeros[i]
    return all_positions

""" for i in range(n):
    # setting a list of index values
        # getting a random index of particles
        # moving the particle with that index the amount in pos_inc
        new_pos = all_positions[i] + pos_inc[i]
        # getting the value for new potential and current potential
        if current_potential is None:
            if g is None:
                current_potential = f(all_positions[i])
                new_potential = f(new_pos)
            else:
                d = np.linalg.norm(all_positions[i][0] - all_positions[i][1])
                current_potential = f(all_positions[i]) + g(d,d_0)
                d = np.linalg.norm(new_pos[0] - new_pos[1])
                new_potential = f(new_pos) + g(d,d_0)
        else:
            if g is None:
                new_potential = f(new_pos)
            else:
                d = np.linalg.norm(new_pos[0] - new_pos[1])
                new_potential = f(new_pos) + g(d,d_0)
        # applying the Metropolis algorithm
        if new_potential < current_potential:
            #all_positions[i + 1] = new_pos
            current_potential = new_potential
            all_positions[i + 1] = new_pos
        else:
            # even if it is bad we can still allow it isn't that crazy depending if it is not too bad
            pot_dif = new_potential - current_potential
            if np.exp(-1* pot_dif) > R[i]:
                #all_positions[i + 1] = new_pos
                current_potential = new_potential
                all_positions[i + 1] = new_pos
            else:
                # if the move is rejected we then reset the zero value so when we update the position 
                # it doesn't add a movement to that particle
                all_positions[i + 1] = all_positions[i]
        count+=1
  """   
""" for i in range(n):
        # setting a list of index values
        val = [i for i in range(len(particles))]
        while len(val) != 0:
            # getting a random index of particles
            idx = np.random.randint(0, len(val))
            index = val.pop(idx)
            # moving the particle with that index the amount in pos_inc
            zeros[i,index] = pos_inc[count]
            new_pos = all_positions[i] + zeros[i]
            # getting the value for new potential and current potential
            if current_potential is None:
                if g is None:
                    current_potential = f(all_positions[i])
                    new_potential = f(new_pos)
                else:
                    d = np.linalg.norm(all_positions[i][0] - all_positions[i][1])
                    current_potential = f(all_positions[i]) + g(d,d_0, K)
                    d = np.linalg.norm(new_pos[0] - new_pos[1])
                    new_potential = f(new_pos) + g(d,d_0, K)
            else:
                if g is None:
                    new_potential = f(new_pos)
                else:
                    d = np.linalg.norm(new_pos[0] - new_pos[1])
                    new_potential = f(new_pos) + g(d,d_0, K)
            # applying the Metropolis algorithm
            if new_potential < current_potential:
                #all_positions[i + 1] = new_pos
                current_potential = new_potential
            else:
                # even if it is bad we can still allow it isn't that crazy depending if it is not too bad
                pot_dif = new_potential - current_potential
                if np.exp(-1* pot_dif/k) > R[i]:
                    #all_positions[i + 1] = new_pos
                    current_potential = new_potential
                else:
                    # if the move is rejected we then reset the zero value so when we update the position 
                    # it doesn't add a movement to that particle
                    zeros[i, index] = zero
            count+=1
        all_positions[i + 1] = all_positions[i] + zeros[i] """



def dA_i(x,mean, variance, ref, K = 500):
    T = 1
    return T*(x - mean)/(variance) - K * (x - ref)

def umbrella(n,step,T=1, l = 1, huh = False, k = 500):

    particles = get_particles()
    cache = np.copy(particles)
    # setting the centers for the umbrellas
    center = 2/(n+1)
    d_0 = []
    A = []
    # making lists for frequency values and for the x values to plot
    x = np.linspace(0.5,2.5,100)
    frequency = [[0.0] * 100]*n
    frequency = np.array(frequency)
    # setting each of the centers to a list
    for i in range(1,n+1):
        d_0.append(0.5 + center * i)
    # starting the umbrella sampling
    for i in range(len(d_0)):
        particles = np.copy(cache)
        # setting the dimers to the appropriate distance
        particles[0,0] = d_0[i]/2
        particles[1,0] = -1*(d_0[i]/2)
        # getting the MC run
        values = run_MC_dimer(dimer_energy,step,particles,0.02*np.sqrt(T),w,d_0[i], K = k, T = T)
        values = np.array(values)
        # calulating the dimerdistances for each step
        dimer_dis = np.linalg.norm(values[:][:,0] - values[:][:,1],axis = 1)
        mean = np.mean(dimer_dis)
        variance = np.var(dimer_dis)
        print(mean, variance)
        # getting the rate of change of free energy
        A.append(dA_i(x,mean, variance, d_0[i]))

        dimer_dis = np.round((dimer_dis - 0.5)*49.5)
        # calculating the normalized frequency of each run
        for value in dimer_dis:
            # since the index values are from 0 - 99 if the value is over we don't consider it
            if int(value) > 99:
                pass
            else:
                frequency[i][int(value)] += 1
        frequency[i] = frequency[i]/step
        if huh:
            frequency[i] *= 50

    # calulating teh scaling factors for each run
    sum = np.sum(frequency, axis = 0)
    sum[sum == 0] = 1
    x = np.linspace(0.5,2.5,100)
    for i in range(n):
        rho = frequency[i]/sum
        # scalling the rate of free energy
        A[i] *= rho
    # getting the full rate of free energy
    A = np.sum(A, axis = 0)
    y = []
    # integrating to get free energy
    for i in range(95):
        y.append(np.trapz(A[0:i + 2], x[0:i + 2]))
    # plotting to check
    y = np.array(y)
    plt.scatter(x[2:97],y - y.min(), s=4, label = "Umbrella Integration", color = "orange")
    plt.xlim(0.55, 2.45)
    #plt.ylim(0, 27.5)
    plt.grid()
    plt.legend()
    plt.xlabel("dimer distance")
    plt.ylabel("free energy")
    plt.savefig(f"dimer_distance_free_energy_umbrella_integration{l}.png")
    plt.clf()
    #plt.show()


def WHAMS(n,step,T=1, K = 500, rev = False, MBAR = False):
    particles = get_particles()
    cache = np.copy(particles)
    # setting the centers for the umbrellas
    center = 2/(n+1)
    d_0 = []
    # making lists for frequency values and for the x values to plot
    x = np.linspace(0.5,2.5,100)
    # setting an initial list for frequency
    # setting each of the centers to a list
    for i in range(1,n+1):
        d_0.append(0.5 + center * i)
    # starting the umbrella sampling
    if rev:
        d_0.reverse()
    vals = []
    particles[0,0] = d_0[0]/2
    particles[1,0] = -1*(d_0[0]/2)
    for i in range(len(d_0)):
        particles = np.copy(cache)
        # setting the dimers to the appropriate distance
        particles[0,0] = d_0[i]/2
        particles[1,0] = -1*(d_0[i]/2)
        # getting the MC run
        values = run_MC_dimer(dimer_energy,step,particles,0.01 * np.sqrt(T),w,d_0[i], K = K, T = T)
        values = np.array(values)
        #particles = values[-1]
        # calulating the dimerdistances for each step
        dimer_dis = np.linalg.norm(values[:][:,0] - values[:][:,1],axis = 1)
        #print(dimer_dis)
        # scaling it so that the dimer distances will match index values
        vals.append(dimer_dis)
        print(f"the mean is:{np.mean(dimer_dis):.3f} and the center is {d_0[i]:.3f}")
    rc_min = None
    rc_max = None
    if rc_min is None:
        rc_min = np.concatenate(vals).min()
    if rc_max is None:
        rc_max = np.concatenate(vals).max()
    xgrid = np.linspace(rc_min, rc_max, 100)
    dtrajs = [np.digitize(rc_traj, xgrid) for rc_traj in vals]
    if MBAR:
        stuff = pyemma.thermo.estimate_umbrella_sampling(
            us_trajs = vals,
            us_dtrajs = dtrajs,
            us_force_constants = [K for i in range(n)],
            us_centers =  d_0,
            estimator = "mbar"
        )
    else:
        stuff = pyemma.thermo.estimate_umbrella_sampling(
            us_trajs = vals,
            us_dtrajs = dtrajs,
            us_force_constants = [K for i in range(n)],
            us_centers =  d_0,
            estimator = "wham"
        )
    xgrid_mean = np.concatenate([xgrid, [2 * xgrid[-1] - xgrid[-2]]])
    xgrid_mean -= 0.5 * (xgrid[1] - xgrid[0])
    F = np.zeros(xgrid_mean.size)
    F[stuff.active_set] = stuff.stationary_distribution
    F = F[1:]
    F = -np.log(F) * T
    return F, vals, xgrid


def get_plots_wham(num, k, umbrellas, steps,j, mbar = False, compare = False, show = False, t = 1):
    x_grids = []
    F_vals = []
    vals = []
    for i in range(0, num):
        if i % 2 == 0:
            temp1, temp2, temp3 = WHAMS(umbrellas, steps, K = k, MBAR = mbar, T = t)
        else:
            temp1, temp2, temp3 = WHAMS(umbrellas, steps, K = k, rev = True, MBAR = mbar, T = t)
        F_vals.append(temp1)
        vals.extend(temp2)
        x_grids.append(temp3)
    F_vals = np.array(F_vals)
    x_grids = np.array(x_grids)
    xgrid = np.mean(x_grids, axis = 0)
    #xgrid[::-1] = xgrid
    mean = np.mean(F_vals, axis = 0)
    stdev = np.std(F_vals, axis = 0)/np.sqrt(num)
    if mbar:
        plt.scatter(xgrid, mean - mean.min(), label = "MBAR", c = "orange", s = 4)
    else:
        plt.scatter(xgrid, mean - mean.min(), label = "WHAM", c = "orange", s = 4)
    plt.xlabel("dimer distance")
    plt.ylabel("free energy")
    plt.grid()
    #plt.xlim(0.4, 2.6)
    #plt.ylim(0, 8)
    plt.legend()
    if compare:
        x = [0.567, 0.841, 1.5, 2.159, 2.433]
        y = [0, -1.087, 0 ,-1.087, 0]

        z = np.polyfit(x, y, 4)
        E = np.poly1d(z)

        x_lin = np.linspace(0.5,2.5,100)
        plt.plot(x_lin,E(x_lin) +1.087, '--', linewidth=2, label='Original potential')
    if i is not None:
        plt.savefig(f"pyemma_dimer_free_energy_average{j}.png")
    if show:
        plt.show()
    plt.clf()

#get_plots_wham(num = 1, k = 500, umbrellas = 35, steps = 50000, j = 25, show = False, mbar = False, t = 1.5)
""" big_T = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
big_T1 = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2]
big_T2 = [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3]
for i in range(10):
    get_plots_wham(num = 2, k = 500, umbrellas = 35, steps = 50000, j = 45 + i, show = False, mbar = False, t = big_T[i])

    get_plots_wham(num = 2, k = 500, umbrellas = 35, steps = 50000, j = 55 + i, show = False, mbar = False, t = big_T1[i])

    get_plots_wham(num = 2, k = 500, umbrellas = 35, steps = 50000, j = 65 + i, show = False, mbar = False, t = big_T2[i])
 """
#get_plots_wham(num = 6, k = 500, umbrellas = 35, steps = 50000, j = 200, show = False, mbar = True, t = 1)
#get_plots_wham(num = 6, k = 500, umbrellas = 35, steps = 50000, j = 210, show = False, mbar = True, t = 0.5)
#get_plots_wham(num = 6, k = 500, umbrellas = 35, steps = 50000, j = 220, show = False, mbar = True, t = 2)



""" umbrella(40, 50000, l = 20, huh = False, T = 1)

umbrella(40, 50000, l = 30, huh = False, T = 0.5)

umbrella(40, 50000, l = 40, huh = False, T = 1.5) """

# pls work man, pls pls pls i will do nice things to u if it works my g
""" for i in range(0,1):
    umbrella(35,100000, l = i, huh = False)
 """

""" for i in range(4,5):
    umbrella(35,50000, l = i, huh = True) """


""" 

K = 10
for i in range(25, 26):
    WHAMS(40,350000, l =i)
    print(i) """
""" 
K = 100
for i in range(17,20):
    umbrella(50,100000, l = i, huh = True)
    print(i)
 """





""" all_positions = run_MC(np.array([-2.7,0]), double_energy, 4000000, step_size = 0.1)
vals = plot_heat(400,300, double_energy)
plt.axis("off")
plt.xlim(-4,4)
plt.ylim(-4,4)
sns.set_style(style = None)
sns.heatmap(data = vals,cmap = "icefire",cbar = False)
#sns.scatterplot(x = all_positions[:,0], y = all_positions[:,1], s = 1, c = "k")
plt.savefig("heat_map_double_well.png")
plt.show() """


""" img = plt.imread("muller_heat.png")
fig, ax = plt.subplots(figsize = (6, 6))
all_positions = run_MC(np.array([-1,1]), mueller_energy, 400000, step_size = 0.1)
plt.xlim(-2,2)
plt.ylim(-0.5,2.5)
sns.scatterplot(x = all_positions[:,0], y = all_positions[:,1], s = 1, c = "white")
ax.imshow(img, extent = [-2,2,-0.5,2.5], aspect = "auto",alpha = 0.95)
sns.despine()
plt.savefig("muller_potential.png")
plt.show() """

""" #,-1.5,1,-0.2,2
vals = plot_heat(200,200,mueller_energy,-2,2,-0.5,2.5)
#vals = vals/ np.linalg.norm(vals)
#vals = vals/np.max(vals)
#plt.xlim(-1.3,1)   
#plt.ylim(0,3)
sns.set_style(style = None)
sns.despine()
sns.heatmap(data = vals,cmap = "icefire",cbar = False, vmin = -10,vmax = -1)
sns.despine()
plt.axis("off")
plt.savefig("muller_heat.png")
plt.axis("on")
vals = plt.imread("muller_heat.png")
plt.show()
plt.imshow(vals, extent = [-2,2,-0.5,2.5])
plt.savefig("exp_new.png")
plt.show() """

""" particles = [[0.4,0],[-0.4,0],[-2.9,0],[-2.2,0],[3,0],[2.2,0],[-2.2,1],[-1,1],[0,1],[1.7,1.8],[1,1],[2.5,1],[-2.3,2],[-1,2],[0,2],[1,2],[2.5,2],[-2.5,3],
            [-1,3],[0,3],[1,3],[2.5,2.8],[-2.4,-1],[-1,-1],[0,-1],[1,-1],[2.3,-1],[-2.5,-2.1],[-1.7,-2.4],[-1,-1.9],[0.2,-2],[1.1,-2],[2.5,-2],
            [-2.5,-3],[-1,-3.1],[-0.1,-3],[1.1,-3],[2.5,-2.9]]
particles = np.array(particles)

positions = run_MC_dimer(dimer_energy,100,particles,0.02)
sns.scatterplot(x = positions[0][2:,0] ,y = positions[0][2:,1], s = 2000)
sns.scatterplot(x = positions[0][:2,0], y = positions[0][:2,1], s = 2000)
plt.show()
sns.scatterplot(x = positions[-1][:,0], y = positions[-1][:,1], s = 2000)
sns.scatterplot(x = positions[-1][:2,0], y = positions[-1][:2,1], s = 2000)
#print(positions[-1])
plt.savefig("dimer_simulation.png")
plt.show() """

""" all_positions = run_MC(np.array([-0.5,1.5]), mueller_energy, 400000, step_size = 0.1)
plt.xlim(-2,2)
plt.ylim(-0.5,2.5)
sns.scatterplot(x = all_positions[:,0], y = all_positions[:,1], s = 1, c = "black")
#plt.savefig("one monte carlo simulation")
plt.show()
print(mueller_energy(all_positions[-1,0], all_positions[-1,1]))


 """



""" 
n = 10
k = 4000000
result = np.empty(shape = (n,k+1,2))
for j in range(2):
    with open(f"double_data{j}.npy","wb") as f:
        for i in range(n):
            if i % 2 == 0:
                all_positions = run_MC(np.array([-2,0]), double_energy, k, step_size = 0.1)
                all_positions = np.array(all_positions)
                result[i] = all_positions
                print(np.shape(result))
            else:
                all_positions = run_MC(np.array([2,0]), double_energy, k, step_size = 0.1)
                all_positions = np.array(all_positions)
                result[i] = all_positions
                print(np.shape(result))
        np.save(f, result)

with open('double_data0.npy', 'rb') as f:
    a = np.load(f)
print(np.shape(a)) """
data1 = run_MC(np.array([-0.8,1.2]), mueller_energy, 2999999,whitener=None, step_size = 0.1)
#data2 = run_MC(np.array([0,0.5]), mueller_energy, 2999999, step_size = 0.1)
data3 = run_MC(np.array([0.5,0]), mueller_energy, 2999999,whitener=None, step_size = 0.1)
data1 = np.array(data1)
#data2 = np.array(data2)
data3 = np.array(data3)
data = np.zeros(shape=(6000000, 2))
data[:3000000] = data1
data[3000000:6000000] = data3
#data[6000000:] = data3
whitener_ = PCA(k=0)
whitener_.get_PCA_matrix(torch.from_numpy(data))

vals = []
centers = np.arange(-0.7, 2, 0.1)
centers = np.ndarray.tolist(centers)
start = [-0.8,1.2]
K = 50
counter = 0
for center in centers:
    positions = run_MC(start, mueller_energy, 300000, step_size=0.1, K=K, d_0 = center, whitener=whitener_) 
    start = positions[-1]
    positions = whitener_.whiten(torch.from_numpy(positions), just_rot=True)
    vals.append(positions[:,0].cpu().detach().numpy())
    print(counter)
    counter+=1
rc_min = None
rc_max = None
if rc_min is None:
    rc_min = np.concatenate(vals).min()
if rc_max is None:
    rc_max = np.concatenate(vals).max()
xgrid = np.linspace(rc_min, rc_max, 100)
dtrajs = [np.digitize(rc_traj, xgrid) for rc_traj in vals]

stuff = pyemma.thermo.estimate_umbrella_sampling(
    us_trajs = vals,
    us_dtrajs = dtrajs,
    us_force_constants = [K for i in range(len(centers))],
    us_centers =  centers,
    estimator = "wham"
)
xgrid_mean = np.concatenate([xgrid, [2 * xgrid[-1] - xgrid[-2]]])
xgrid_mean -= 0.5 * (xgrid[1] - xgrid[0])
F = np.zeros(xgrid_mean.size)
F[stuff.active_set] = stuff.stationary_distribution
F = F[1:]
F = -np.log(F)
plt.scatter(xgrid, F)
plt.show()
with open("mueller_free_energy_y", "wb") as f:
    np.save(f, F)
with open("mueller_free_energy_x", "wb") as f:
    np.save(f, xgrid)

n = 66
k = 4000000
result = np.empty(shape = (n,k+1,2))
for j in range(2, 4):
    with open(f"dimer_data{j}.npy","wb") as f:
        for i in range(n):
            if i % 3 == 0:
                all_positions = run_MC(np.array([-0.8,1.2]), mueller_energy, k, step_size = 0.1)
                all_positions = np.array(all_positions)
                result[i] = all_positions
                print(np.shape(result))
            elif i % 3 == 1:
                all_positions = run_MC(np.array([0,0.5]), mueller_energy, k, step_size = 0.1)
                all_positions = np.array(all_positions)
                result[i] = all_positions
                print(np.shape(result))
            else:
                all_positions = run_MC(np.array([0.5,0]), mueller_energy, k, step_size = 0.1)
                all_positions = np.array(all_positions)
                result[i] = all_positions
                print(np.shape(result))
        np.save(f, result)

with open('mueller_data3.npy', 'rb') as f:
    a = np.load(f)
print(np.shape(a))




""" y_1 = []
x = np.linspace(0.5,2.3, 20)
for k in range(20):
    vals = []
    x = np.linspace(-3.6,3.6,7)
    y = np.linspace(-3.6,3.6,7)
    x = np.round(x, decimals = 2)
    y = np.round(y, decimals = 2)
    for i in range(7):
        for j in range(7):
            if (x[i] != 0 or y[j] != 0) and (x[i] != -1.2 or y[j] != 0) and (x[i] != 1.2 or y[j] != 0) and (x[i] != -2.4 or y[j] != 0) and (x[i] != 2.4 or y[j] != 0):
                vals.append(np.array([x[i],y[j]]))
    particles = [np.array([0.4,0]),np.array([-0.4,0])]
    for i in range(36):
        randomnum = np.random.randint(len(vals))
        particles.append(vals.pop(randomnum))
    particles = np.array(particles)
    d_0 = np.linspace(0.2,1.3,20)
    particles[0] = [d_0[k],0]
    particles[1] = [-1*d_0[k],0]
    y_1.append(dimer_energy(particles))
    #print(len(y_1))
x = np.linspace(0.5,2.3, 20)
np.array(y_1)
plt.scatter(x, y_1, s= 1)
plt.show() """


