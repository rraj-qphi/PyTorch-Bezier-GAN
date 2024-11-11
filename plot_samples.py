"""
dpiTo plot and visualize the samples

Author(s): Rohit Raj (rohit.raj@ihs.uni-stuttgart.de)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import itertools


def gen_grid(d: int, 
             points_per_axis: int, 
             lb: int=0, 
             rb: int=1):
    '''Generate a grid in a d-dimensional space
    within the range[lb, rb] for each axis '''

    lincoords = []
    for i in range(0, d):
        lincoords.append(np.linspace(lb, rb, points_per_axis))
    coords = list(itertools.product(*lincoords))

    return np.array(coords)



def plot_shape(xys, z1, z2, ax, scale, scatter,  symm_axis, **kwargs):
    xscl = scale
    yscl = scale

    if scatter:
        if 'c' not in kwargs:
            kwargs['c'] = cm.rainbow(np.linspace(0, 1, xys.shape[0]))
        
        ax.scatter(*zip(*[(x * xscl + z1, y * yscl + z2) for (x, y) in xys]), edgecolors='None', **kwargs)

    else:
        ax.plot(*zip(*[(x * xscl + z1, y * yscl + z2) for (x, y) in xys]), **kwargs)

    if symm_axis == 'y':
        plt.fill_betweenx( *zip( *[(y * yscl + z2, -x * xscl + z1, x * xscl + z1) for (x, y) in xys]), color='grey', alpha=.2)

    elif symm_axis == 'x':
        plt.fill_between(*zip(*[(x * xscl + z1, -y * yscl + z2, y * yscl + z2) for (x, y) in xys]), color='grey', alpha=.2)


def plot_samples(Z, X, scale=0.8, points_per_axis=None, scatter=True, symm_axis=None, annotate=False, fname=None, **kwargs):
    ''' Plot shapes given design space and latent space coordinates '''

    plt.rc("font", size=12)

    if Z is None or Z.shape[1] != 2 or points_per_axis is None:
        N = X.shape[0]
        points_per_axis = int(N**.5)
        bounds = (0., 1.)
        Z = gen_grid(2, points_per_axis, bounds[0], bounds[1])

    scale /= points_per_axis

    # Create a 2D plot
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111)  # three inegres as (nrows, ncols, index)

    for (i, z) in enumerate(Z):
        plot_shape(X[i], z[0], .3*z[1], ax, scale, scatter, symm_axis, **kwargs)
        if annotate:
            label = '{0}'.format(i+1)
            ax.annotate(label, xy=(z[0], z[1]), size=10)

    plt.xticks([])
    plt.yticks([])
    plt.axis('off')
    plt.axis('equal')
    plt.tight_layout()
    #plt.show()
    plt.savefig(fname+'.svg', dpi=600)
    plt.close()
