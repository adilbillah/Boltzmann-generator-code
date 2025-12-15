import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
import itertools
import gc
from matplotlib.patches import Polygon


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
        whitened_value = torch.matmul(torch.transpose(self.U[:,:n], 0, 1).to(value.device), rotated_value)
        if not just_rot:
            whitened_value = torch.matmul(torch.diag(1 / torch.sqrt(self.Lambda))[:n,:n].to(value.device), whitened_value)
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
            result = torch.matmul(torch.sqrt(torch.diag(self.Lambda)).to(value.device), zeros)
            result = torch.matmul(self.U, result)
        else:
            result = torch.matmul(self.U, zeros)
        return torch.transpose(result, 0, 1)
    
class multiply_by(torch.nn.Module):
    def __init__(self, val):
        super().__init__()
        self.val = val

    def forward(self, x):
        return x * self.val
    


class NVP(torch.nn.Module):

    def __init__(self, n: int):
        super().__init__()
        self.S = torch.nn.Sequential(torch.nn.Linear(n // 2, 200), torch.nn.Tanh(),
                                     torch.nn.Linear(200, 200), torch.nn.Tanh(),
                                      torch.nn.Linear(200, n - n // 2), torch.nn.Tanh())
        self.S.to("cuda:0")
        self.T = torch.nn.Sequential(torch.nn.Linear(n // 2, 200),torch.nn.SiLU(),
                                     torch.nn.Linear(200, 200),torch.nn.SiLU(),
                                      torch.nn.Linear(200, n - n // 2))
        self.T.to("cuda:0")

    def Fxz(self, x):
        """
        param value: the inputted tensor
        return: The NVP coupling layer applied to the tensor
        """
        num_dim = torch.Tensor.size(x, dim=1)
        d = num_dim // 2
        # setting an empty tensor to store the result of the coupling layer equations
        z = torch.empty(torch.Tensor.size(x), device = x.device)
        # setting the values which won't change

        # Getting the S and T values
        x_first_half = x[:, 0:d]
        S = self.S(x_first_half)
        T = self.T(x_first_half)
        # Applying the invertible transformation onto the other dimensions
        z[:, 0:d] = x_first_half
        z[:, d:] = x[:, d:] * torch.exp(S)+ T
        Rxz = torch.sum(S, 1)
        return z, Rxz
    
    def Fzx(self, z):
        """
        param value: the inputted tensor
        return: the inverse NVP coupling of the inputted tensor
        """
        num_dim = torch.Tensor.size(z, dim=1)
        d = num_dim // 2
        # setting an empty tensor to store the inverse values
        x = torch.empty(torch.Tensor.size(z), device = z.device)
        # getting the S and T values
        z_first_half = z[:, 0:d]
        S = self.S(z_first_half)
        T = self.T(z_first_half)
        # keeping the first 0:d elements the same since we didn't change it

        # inverting the transformed values
        x[:, 0:d] = z_first_half
        x[:, d:] = (z[:, d:] - T) * torch.exp(-1 * S)
        Rzx = -1 * torch.sum(S, 1)
        return x, Rzx
    


class REAL_NVP(NVP):

    def __init__(self, n: int):
        """
        param n: the number of dimension of the tensor which the model will be trained on
        """
        super().__init__(n)

    def Fxz_coupled(self, x):
        """
        param value: the inputted tensor
        return: the result of applying the full NVP block
        """
        num_dim = torch.Tensor.size(x, dim=1)
        d = num_dim // 2
        # getting the first layer of NVP
        first_layer, Rxz = self.Fxz(x)
        # flipping the values so that when the second NVP layer is done it will transform the other dimension
        empty = torch.empty(torch.Tensor.size(x), device="cuda:0")
        if num_dim % 2 == 0:
            empty[:, 0:d] = first_layer[:, d:]
            empty[:, d:] = first_layer[:, 0:d]
        else:
            empty[:, 0:d + 1] = first_layer[:, d:]
            empty[:, d + 1:] = first_layer[:, 0:d]
        # getting the second layer of NVP
        z, temp = self.Fxz(empty)
        Rxz = Rxz + temp
        empty = torch.empty(torch.Tensor.size(x), device="cuda:0")
        return z, Rxz

    def Fzx_coupled(self, z):
        """
        param result: the inputted tensor (usually a resulting tensor from forward() )
        return: the inverse of the NVP block (The original data)
        """
        num_dim = torch.Tensor.size(z, dim=1)
        d = num_dim // 2
        first_layer, Rzx = self.Fzx(z)
        # flipping the values since we flipped them in the forward process
        empty = torch.empty(torch.Tensor.size(z), device="cuda:0")
        if num_dim % 2 == 0:
            empty[:, 0:d] = first_layer[:, d:]
            empty[:, d:] = first_layer[:, 0:d]
        else:
            empty[:, 0:d] = first_layer[:, d + 1:]
            empty[:, d:] = first_layer[:, 0:d + 1]
        # getting the inverse of the first layer to get back the original data
        x, temp = self.Fzx(empty)
        Rzx = temp + Rzx
        return x, Rzx


class BG(torch.nn.Module):

    def __init__(self, n, energy, k=None, num_layers=1, k_func = None):
        super().__init__()
        self.k_func = k_func
        self.energy = energy
        self.n = n
        self.k = k
        self.layers = torch.nn.ModuleList()
        self.whiten = False
        if k is not None:
            self.whiten = True
            self.whitener = PCA(self.k)
            self.n -= self.k
        for i in range(num_layers):
            self.layers.append(REAL_NVP(self.n))
        self.layers_rev = self.layers[::-1]

    def whiten(self, value):
        if self.whiten:
            return self.whitener.whiten(value)
        else:
            return value
        
    def unwhiten(self, value):
        if self.whiten:
            return self.whitener.unwhiten(value)
        else:
            return value
        
    def Fxz_full(self, x):
        for i, layer in enumerate(self.layers):
            if i == 0:
                z, Rxz = layer.Fxz_coupled(x)
            else:
                z, temp = layer.Fxz_coupled(z)
                Rxz += temp
        return z, Rxz
    
    def Fzx_full(self, z):
        for i, layer in enumerate(self.layers_rev):
            if i == 0:
                x, Rzx = layer.Fzx_coupled(z)
            else:
                x, temp = layer.Fzx_coupled(x)
                Rzx += temp
        return x, Rzx
    

    def get_loss_KL(self, size, z = None):
        if z is None:
            z = torch.randn(size = size, device="cuda:0")
        x, Rzx = self.Fzx_full(z)
        losses = self.energy(x) - Rzx
        # this doesn't run since k_func is None
        if self.k_func is not None:
            RC_vals = self.get_loss_RC(x)
            losses += torch.log(RC_vals)
        if losses.mean() > 1000:
            return torch.full(5, fill_value=1000)
        else:
            return losses

    def get_loss_ML(self, x, T=1):
        z, Rxz = self.Fxz_full(x)
        z_energy = torch.sum(z * z, dim=1)/(T * 2)
        losses = z_energy - Rxz
        return losses

    def get_weights(self, size, T=1):
        """doesn't actually sample anything just gives KL loss values"""
        z = torch.randn(size=size, device="cuda:0")
        x, Rzx = self.Fzx_full(z)
        z_energy = torch.sum(z * z, dim=1)/(T * 2)
        weights = -self.energy(x) + z_energy + Rzx
        weights = torch.exp(weights)
        return x, weights

    def get_histograms(self, vals, weights, num_bins=50):
        return torch.histogram(vals, bins=num_bins,
                                weights=weights, density=True)
    
class Kernel_estimate():

    def __init__(self, Kernel_function, h, device, give_log=True):
        self.K = Kernel_function
        self.h = h
        self.device = device
        self.centers = torch.empty(1, device=self.device)
        self.give_log = give_log

    def pick_RC_centers(self, centers):
        self.centers = centers.to(self.device)

    def kernel_density_estimate(self, values):
        result = torch.zeros(values.size(dim=0), device=self.device)
        for i, center in enumerate(self.centers):
            result = result + self.K((values - center)/self.h)
        result = result/values.size(dim=0)
        result = result/self.h
        if self.give_log:
            return -torch.log(result)
        else:
            return result



def double_energy(position):
    x_vals = position[:,0]
    y_vals = position[:,1]
    a = 1
    b = 6
    c = 1
    d = 1
    return (0.25 * a * x_vals**4) - (0.5 * b * x_vals**2) + (c* x_vals) + (0.5*d*y_vals**2)

def mueller_energy(position):
    x_vals = position[:,0]
    y_vals = position[:,1]
    a = [-1,-1,-6.5,0.7]
    b = [0,0,11,0.6]
    c = [-10,-10,-6.5,0.7]
    aa = [-200,-100,-170,15]
    x_i = [1, 0, -0.5, -1]
    y_i = [0, 0.5, 1.5, 1]
    total = 0
    alpha = 0.1
    for i in range(4):
        val = (a[i] * ((x_vals-x_i[i])**2)) + (b[i] * ((x_vals-x_i[i])*(y_vals-y_i[i]))) + (c[i] * ((y_vals-y_i[i])**2))
        exp = torch.exp(val)
        total += aa[i]* exp * alpha
    return total

def Guassian(x):
    return torch.exp(-0.5 * x * x)/(np.sqrt(2 * np.pi))


batch_size = 1000
runs = 1000
num_dimensions = 2
size = num_dimensions


def trainer(data, model, num_runs, training_parameters, batch_size=batch_size, whitener=None):
    losses = []
    loss_KL = 0
    loss_ML = 0
    loss_RC = 0
    for i in range(num_runs):
        optimizer.zero_grad()
        if training_parameters["KL loss"]:
            loss_KL = model.get_loss_KL(size=(batch_size, num_dimensions)).mean() 
            losses.append(float(loss_KL))
            #loss_KL.backward(retain_graph=True)
        if training_parameters["ML loss"]:
            data_portion = torch.from_numpy(data[i * batch_size:(i + 1) * batch_size])
            loss_ML = model.get_loss_ML(x=data_portion.cuda()).mean()
            losses.append(float(loss_ML))
            #loss_ML.backward(retain_graph=True)
        if training_parameters["Custom loss"] is not None:
            values, R = model.Fzx_full(torch.randn(size=(batch_size, num_dimensions), device="cuda:0"))
            values = whitener.whiten(values, just_rot=True)
            values = values[:,0]
            loss_RC = training_parameters["Custom loss"](values).mean()
            losses.append(float(loss_RC))
            #loss_RC.backward(retain_graph=True)
        loss = loss_KL + loss_ML + loss_RC
        loss.backward(retain_graph=True)
        # printing the loss value after every 50 runs
        if i % 50 == 10:
            print((losses[-1] + losses[-2]) / 2)
        wandb.log({"loss_ML": loss_ML, "loss_KL": loss_KL, "loss_RC": loss_RC})
        optimizer.step()
        torch.cuda.empty_cache()


""" wandb.init(
    # set the wandb project where this run will be logged
    project="Boltzmann generator",

    # track hyperparameters and run metadata
    config={
    "learning_rate": 0.001,
    "architecture": "REAL NVP",
    "dataset": "Monte Carlo",
    "epochs": 1,
    "activation_function": "Hardtanh"
    }
) """

custom_loss = Kernel_estimate(Kernel_function=Guassian, h = 0.6, device="cuda:0")
#custom_loss.pick_RC_centers(torch.arange(-1, 3, 0.25, device="cuda:0"))

custom_loss.pick_RC_centers(torch.tensor([ -0.5,-0.25, 0, 0.25], device="cuda:0"))
# -0.5, -0.25, 0, 0.25, 0.5,
# initializing the network

torch.cuda.empty_cache()
model = BG(n = num_dimensions, energy=mueller_energy, num_layers = 30)
#model.load_state_dict(torch.load("Bolzmann_weights_alanaine.pth"))

model.load_state_dict(torch.load("Bolzmann_weights_random.pth"))

model.eval()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
torch.cuda.empty_cache()
with open("nup_data_gooder.npy", "rb") as f:
    data = np.load(f)
    data = data.astype(np.float32)
    data = data.reshape(-1, 3*153)
    #np.random.shuffle(data)
    for epoch in range(1):
        #np.random.shuffle(data)
        training_parameters = {"KL loss": False,
                       "ML loss": True,
                       "Custom loss": None}
        #trainer(data=data, model=model, num_runs = 5000, training_parameters=training_parameters, batch_size=200)
    torch.cuda.empty_cache()
    training_parameters = {"KL loss": True,
                       "ML loss": False,
                       "Custom loss": custom_loss.kernel_density_estimate}
    #trainer(data=data, model=model, num_runs = 200, training_parameters=training_parameters, whitener=whitener)


#torch.save(model.state_dict(), "Bolzmann_weights_alanaine.pth")

#print(data[0])
#print(data[2000001])
""" start, R = model.Fxz_full(torch.from_numpy(data[0:1].astype(np.float32)).cuda())
end, R = model.Fxz_full(torch.from_numpy(data[168366:168367].astype(np.float32)).cuda())
zero = torch.empty(size=(10000, 153 * 3), device="cuda:0")
for i in range(10000):
    zero[i] = start + (end - start) * i/9999
#zero, R = model.Fzx_full(torch.randn(size=(10000,66), device="cuda"))
with open("interpolate_4.npy", "wb") as f:
    zero, R = model.Fzx_full(zero)
    zeros = zero.cpu().detach().numpy()
    zeros = zeros.reshape(-1, 153, 3)
    np.save(f, zeros)
print(data[0])
print(zeros[0]) """

""" x, weights = model.get_weights(size=(600000, 2))
data = whitener.whiten(torch.from_numpy(data), just_rot=True)
vals = whitener.whiten(x.to("cpu"), just_rot=True)
vals_ = vals[:,0]


#tuple_vals = model.get_histograms(vals=vals, weights=weights)
tuple_vals = torch.histogram(vals_.to("cpu"), bins=100, weight=weights.to("cpu"), density=True, range=(-0.75,1.75))
x = tuple_vals[1][1:]
y = tuple_vals[0]
#y = y/weights.to("cpu").sum()
x = x.cpu().detach().numpy()
y = y.cpu().detach().numpy()
index_list = []
for i, val in enumerate(x):
    if val < 1.3 and val > 0.7:
        index_list.append(i)
x = np.delete(x, index_list)
y = np.delete(y, index_list)
y = -np.log(y)
print(np.min(y))
#plt.scatter(x, y + 2 -np.min(y), s = 6, color="orange")
plt.xlabel("x_proj coordinate")
plt.ylabel("free energy")
plt.title("free energy of Mueller well (KL+RC)")
with open("mueller_free_energy_y_boltzmann_2", "rb") as f:
    y_1_vals = np.load(f)
with open("mueller_free_energy_x_boltzmann_2", "rb") as f:
    x_1_vals = np.load(f)
with open("mueller_free_energy_y_boltzmann", "rb") as f:
    y_2_vals = np.load(f)
with open("mueller_free_energy_x_boltzmann", "rb") as f:
    x_2_vals = np.load(f)
with open("mueller_free_energy_y", "rb") as f:
    y_vals = np.load(f)
with open("mueller_free_energy_x", "rb") as f:
    x_vals = np.load(f)
plt.scatter(x_1_vals, y_1_vals + 4, s = 5, color = "green", label = "RC centered around -0.25")
plt.scatter(x_2_vals, y_2_vals + 10.8, s = 5, color = "orange", label = "RC centered around 1")
plt.plot(x_vals, y_vals, color="black")
plt.legend()
plt.show() """
# printing graphs of the transformation and loss values
""" b = a[a[:,0] > 1.25]
b = b[b[:,0] < 2.75]
b = b[b[:,1] < 2]
b = b[b[:,1] > -2]
c = a[a[:,0] < -1]
c = c[c[:,0] > -2.5]
c = c[c[:,1] < 2]
c = c[c[:,1] > -2]
img = plt.imread("heat_map_double_well.png")
fig, ax = plt.subplots(figsize = (6, 6))
#all_positions = run_MC(np.array([-1,1]), mueller_energy, 400000, step_size = 0.1)
plt.xlim(-4,4)
plt.ylim(-4,4)
#sns.scatterplot(x = all_positions[:,0], y = all_positions[:,1], s = 1, c = "white")
ax.imshow(img, extent = [-4,4,-4,4], aspect = "auto",alpha = 0.95)
plt.axis("off")
#plt.savefig("muller_potential.png")
#plt.show()
plt.scatter(b[:10000,0], b[:10000,1], s=3, c = "orange")
plt.scatter(c[:10000,0], c[:10000,1], s=3, c = "blue")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("original data")
plt.xlim(-4,4)
plt.ylim(-4,4)
plt.savefig("BG4_orginal_data.png")

plt.show() """
""" vals, Rxz = model.Fxz_full(torch.from_numpy(b[:10000]).cuda())
vals2, Rxz = model.Fxz_full(torch.from_numpy(c[:10000]).cuda())
vals3, Rxz = model.Fxz_full(torch.from_numpy(d[:10000]).cuda())
vals = vals.cpu().detach().numpy()
vals2 = vals2.cpu().detach().numpy()
vals3 = vals3.cpu().detach().numpy()
#vals = np.append(vals, vals2)
fig, ax = plt.subplots()
ax.scatter(vals[:,0], vals[:,1], s = 3, c = "orange")
ax.scatter(vals2[:,0], vals2[:,1], s = 3, c = "blue")
ax.scatter(vals3[:,0], vals3[:,1], s = 3, c = "red")
ax.set_xlabel("z1")
ax.set_ylabel("z2")
#plt.xlim(-8,8)
#plt.ylim(-8,8)
ax.set_title("latent space transformation of data")
wandb.log({"chart_0": fig})
#plt.savefig("BG4_latent_space.png")
plt.clf()
plt.scatter(vals[:,0], vals[:,1], s = 3, c = "orange")
plt.scatter(vals2[:,0], vals2[:,1], s = 3, c = "blue")
plt.scatter(vals3[:,0], vals3[:,1], s = 3, c = "red")
plt.xlabel("z1")
plt.ylabel("z2")
plt.xlim(-4,4)
plt.ylim(-4,4)
plt.title("Transformation with KL + RC training (Mueller well)")
plt.show()
vals, R = model.Fzx_full(torch.from_numpy(vals).cuda())
vals2, R = model.Fzx_full(torch.from_numpy(vals2).cuda())
vals3, R = model.Fzx_full(torch.from_numpy(vals3).cuda())
vals = vals.cpu().detach().numpy()
vals2 = vals2.cpu().detach().numpy()
vals3 = vals3.cpu().detach().numpy()
plt.scatter(vals[:,0], vals[:,1], s = 3, c = "orange")
plt.scatter(vals2[:,0], vals2[:,1], s = 3, c = "blue")
plt.scatter(vals3[:,0], vals3[:,1], s = 3, c = "red")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("original data")
plt.xlim(-1.5,1.5)
plt.ylim(-0.25,2.25)
plt.show()
vals= whitener.whiten(torch.from_numpy(vals).cuda(), just_rot=True)
vals2 = whitener.whiten(torch.from_numpy(vals2).cuda(), just_rot=True)
vals3 = whitener.whiten(torch.from_numpy(vals3).cuda(), just_rot=True)
vals = vals.cpu().detach().numpy()
vals2 = vals2.cpu().detach().numpy()
vals3 = vals3.cpu().detach().numpy()
plt.scatter(vals[:,0], vals[:,1], s = 3, c = "orange")
plt.scatter(vals2[:,0], vals2[:,1], s = 3, c = "blue")
plt.scatter(vals3[:,0], vals3[:,1], s = 3, c = "red")
plt.show()
#plt.scatter(a[:10000,0],a[:10000,1])
#plt.show()
fig, ax = plt.subplots()
random = torch.randn(10000,2)
vals, Rzx = model.Fzx_full(random.to("cuda:0"))
vals = vals.cpu().detach().numpy()
ax.scatter(vals[:,0], vals[:,1], s = 3)
wandb.log({"chart_1": fig})
#plt.show() """

""" 
empty = torch.zeros(100,2, device = "cuda:0")
increment = torch.arange(-4,4,8/100)
empty[:,0] = increment
empty1, R = model.forward(empty)
vals = model.sample_free_energy(empty1)
vals = vals.cpu().detach().numpy()
increment = increment.cpu().detach().numpy()
plt.scatter(increment, vals, s = 2)
plt.xlabel("x1")
plt.ylabel("free energy")
plt.title("free energy plot with BG")

plt.savefig("BG4_free_energy.png")

plt.show() """
torch.save(model.state_dict(), "Bolzmann_weights_random.pth")

fig, ax = plt.subplots(1, 2)
vals = np.random.randn(10000, 2)
y = np.zeros(62)
x = np.arange(-1.5, 1.6, 0.05)
print(x)
print(x.shape)
print(y.shape)
ax[0].scatter(x , y, color = "black", s = 0.4)

ax[0].text(-1.1, -0.5, "A", color = "black")
ax[0].text(0.9, -0.5, "B", color = "black")
ax[0].scatter(-1, 0, s = 10, color = "black")
ax[0].scatter(1, 0, s = 10, color = "black")
ax[0].scatter(vals[:, 0], vals[:, 1], color = "blue", s = 1, alpha = 0.1)

pts = np.array([[1.55, 0.1], [1.55,-0.1], [1.7,0]])

#plt.xticks([])
#plt.yticks([])
#plt.grid()

#plt.show()
val = torch.arange(-1.5, 1.6, 0.05)
zero = torch.zeros(62, 2)
zero[:, 0] = val
val, r = model.Fzx_full(zero.cuda())
val = val.cpu().detach().numpy()
val2, r = model.Fzx_full(torch.randn(size=(10000, 2)).cuda())
val2 = val2.cpu().detach().numpy()
val3 = torch.Tensor([[-1, 0], [1, 0]])
val3, r = model.Fzx_full(val3.cuda())
val3 = val3.cpu().detach().numpy()

ax[1].scatter(val[:, 0], val[:, 1], color = "black", s = 0.4)
ax[1].scatter(val2[:, 0], val2[:, 1], color = "red", s = 1, alpha = 0.05)
ax[1].scatter(val3[0, 0], val3[0, 1], s = 10, color = "black")
ax[1].scatter(val3[1, 0], val3[1, 1], s = 10, color = "black")
ax[1].text(val3[0, 0], val3[0, 1] - 1, "A", color = "black")
ax[1].text(val3[1, 0], val3[1, 1] - 1, "B", color = "black")
#ax[0].set_title("latent space    ")
#ax[1].set_title("                                                    original space")
ax[1].axis("off")
ax[0].axis("off")

plt.show()

