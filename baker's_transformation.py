# %% md
# BAKER'S TRANSFORMATION AND TRAJECTORY PROBABILITIES
# %% md
## Functions
# %%
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from scipy.stats import truncnorm
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist


def baker_trans_forward(x_old, p_old):
    if x_old < 1 / 2:
        x_new = 2 * x_old
        p_new = p_old / 2
    if x_old >= 1 / 2:
        x_new = 2 * x_old - 1
        p_new = (p_old + 1) / 2

    return x_new, p_new


def baker_trans_backward(x_old, p_old):
    if p_old < 1 / 2:
        x_new = x_old / 2
        p_new = 2 * p_old
    if p_old >= 1 / 2:
        x_new = (x_old + 1) / 2
        p_new = 2 * p_old - 1

    return x_new, p_new


def sim_forward(m, beta, iterations, N):
    traj_x = np.zeros((iterations, N))
    traj_p = np.zeros((iterations, N))

    x_initial = np.random.rand(N)

    # p initial should be bolzmann dist but still from 0 and 1, so i create here a truncated gaussian
    scale = np.sqrt(m / beta)
    a, b = (0 - 0) / scale, (1 - 0) / scale  # lower and upper in standard deviations
    p_initial = truncnorm.rvs(a, b, loc=0, scale=scale, size=N)

    x_p_initial = list(zip(x_initial, p_initial))

    for idx, (x, p) in enumerate(x_p_initial):
        for j in range(iterations):
            traj_x[j, idx] = x
            traj_p[j, idx] = p
            x, p = baker_trans_forward(x, p)
    return traj_x, traj_p


def sim_backward(m, beta, iterations, N):
    traj_x = np.zeros((iterations, N))
    traj_p = np.zeros((iterations, N))

    x_initial = np.random.rand(N)

    # p initial should be bolzmann dist but still from 0 and 1, so i create here a truncated gaussian
    scale = np.sqrt(m / beta)
    a, b = (0 - 0) / scale, (1 - 0) / scale  # lower and upper in standard deviations
    p_initial = truncnorm.rvs(a, b, loc=0, scale=scale, size=N)

    x_p_initial = list(zip(x_initial, p_initial))

    for idx, (x, p) in enumerate(x_p_initial):
        for j in range(iterations):
            traj_x[j, idx] = x
            traj_p[j, idx] = p
            x, p = baker_trans_backward(x, p)
    return traj_x, traj_p


####################################

# If i want to do both better to use a combination and use same initial vectors
def sim_forward_and_backward(m, beta, iterations, N):
    traj_x_for = np.zeros((iterations, N))
    traj_p_for = np.zeros((iterations, N))
    traj_x_back = np.zeros((iterations, N))
    traj_p_back = np.zeros((iterations, N))

    # initial vector

    x_initial = np.random.rand(N)

    scale = np.sqrt(m / beta)
    a, b = (0 - 0) / scale, (1 - 0) / scale  # lower and upper in standard deviations
    p_initial = truncnorm.rvs(a, b, loc=0, scale=scale, size=N)

    x_p_initial = list(zip(x_initial, p_initial))

    # simulation
    for idx, (x0, p0) in enumerate(x_p_initial):
        x_f, p_f = x0, p0
        x_b, p_b = x0, p0

        for j in range(iterations):
            # forward trajectory
            traj_x_for[j, idx] = x_f
            traj_p_for[j, idx] = p_f
            x_f, p_f = baker_trans_forward(x_f, p_f)

            # backward trajectory
            traj_x_back[j, idx] = x_b
            traj_p_back[j, idx] = p_b
            x_b, p_b = baker_trans_backward(x_b, p_b)
    return traj_x_for, traj_p_for, traj_x_back, traj_p_back


##################################

def trajecoty_cluster_probabilities(traj_x, traj_p, k, N):
    traj = np.stack([traj_x, traj_p], axis=-1)
    X = traj.transpose(1, 0, 2).reshape(N, -1)

    kmeans = KMeans(n_clusters=k, random_state=0).fit(X)
    labels = kmeans.labels_

    # show how many trajectories fall in each cluster
    unique, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()

    return unique, counts, probs, labels


def plot_cluster(traj_x, traj_p, labels, cluster_to_plot):
    indices = np.where(labels == cluster_to_plot)[0]
    plt.figure(figsize=(8, 6))

    # Plot each trajectory in the cluster
    for idx in indices:
        plt.plot(traj_x[:, idx], traj_p[:, idx], alpha=0.5, marker='o')
    plt.xlabel('x')
    plt.ylabel('p')
    plt.title(f'Trajectories in cluster {cluster_to_plot} (N={len(indices)})')
    plt.grid(True)
    plt.show()


#######################
# match forward and backward clusters

def compute_cluster_centroids(traj_x, traj_p, labels, k):  # computing avg trajectory of cluster
    centroids = []
    for cluster in range(k):
        indices = np.where(labels == cluster)[0]
        traj = np.stack([traj_x[:, indices], traj_p[:, indices]], axis=-1)
        traj_flat = traj.transpose(1, 0, 2).reshape(len(indices), -1)
        centroid = traj_flat.mean(axis=0)
        centroids.append(centroid)
    return np.array(centroids)


#%%
### Paramaters
N = 10 ** 6  # number of experinemts
iterations = 6  # number of iterations of the baker's transformation
m = 1  # mass
beta = 1  # inverse temp
k = 700  # number of clusters\
alpha = 2


# %%
# MAIN SIMULATION FORWARD AND BACKWARD IN TIME

traj_x_for, traj_p_for, traj_x_back, traj_p_back = sim_forward_and_backward(m, beta, iterations, N)

_, _, probs_for, labels_for = trajecoty_cluster_probabilities(traj_x_for, traj_p_for, k, N)

_, _, probs_back, labels_back = trajecoty_cluster_probabilities(traj_x_back, traj_p_back, k, N)

# %%
plot_cluster(traj_x_for, traj_p_for, labels_for, 20)
#plot_cluster(traj_x_for, traj_p_for, labels_for, 20)

#plot_cluster(traj_x_back, traj_p_back, labels_back, 100)


# %%
# matching forward and backward
# 1) flipping the backward traj:
traj_x_back_flipped = traj_x_back[::-1, :]  # reversed in time axis
traj_p_back_flipped = traj_p_back[::-1, :]

# 2) computing the avg trajectory of each cluster which will be cheaper in computation to match instead of single trajectories
forward_centroids = compute_cluster_centroids(traj_x_for, traj_p_for, labels_for, k)
backward_centroids = compute_cluster_centroids(traj_x_back_flipped, traj_p_back_flipped, labels_back, k)

# 3) calculate euclidian distances between avg traj of cluster as they are points in 2*iterations dimention space
dist_matrix_for_back = cdist(forward_centroids, backward_centroids)

# 4) find match
matching_for_back = np.argmin(dist_matrix_for_back,
                              axis=1)  # the idx place is the forward and matching_for_back[idx] is the backward match

# %%
# visualization
for f_cluster, b_cluster in enumerate(matching_for_back):
    print(f"Forward cluster {f_cluster} matches backward cluster {b_cluster}")
    # plot_cluster(traj_x_for, traj_p_for, labels_for, f_cluster)
    # plot_cluster(traj_x_back, traj_p_back, labels_back, b_cluster)
# %%
# compute likelihood
# match backward probabilities according to matching_for_back
traj_probabilities = [(prob_for, probs_back[matching_for_back[idx]])
                      for idx, prob_for in enumerate(probs_for)]

likelihoods = np.array([prob_for / (prob_for + prob_back)
                        for prob_for, prob_back in traj_probabilities])

plt.plot(likelihoods)
# %%
""""# matching forward real- time and alpha-time
traj_p_for_alpha = traj_p_for/alpha
_,_,probs_for_alpha, labels_for_alpha = trajecoty_cluster_probabilities(traj_x_for, traj_p_for_alpha, k, N)
forward_centroids_real = compute_cluster_centroids(traj_x_for, traj_p_for, labels_for, k)
forward_centroids_alpha = compute_cluster_centroids(traj_x_for, traj_p_for_alpha, labels_for_alpha, k)

dist_matrix_for_alpha = cdist(forward_centroids_real,forward_centroids_alpha)

matching_for_alpha = np.argmin(dist_matrix_for_alpha, axis=1)""""





