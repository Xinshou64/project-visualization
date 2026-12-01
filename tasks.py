"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    ax.contourf(xx,yy,region)
    ax.scatter(X[:,0],X[:,1],c=y)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    levels=np.linspace(0,1,11)#等分成10份 
    for k, ax in enumerate(axes):
        im=ax.contourf(xx,yy,probabilities[...,k],levels=levels)
        ax.set_title(class_names[k])
        ax.figure.colorbar(im,ax=ax)

        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    for label,species in [(1,"versicolor"),(2,"virginica")]:#选择后面两个物种
        flowers=X[y==label]
        ax.scatter(flowers[:,0],flowers[:,1],flowers[:,2],label=species)
    w2,w3,w4=model.coef_[0]
    b=model.intercept_[0]
    xx,yy=np.meshgrid(
        [X[:,0].min(),X[:,0].max()],
        [X[:,1].min(),X[:,1].max()]
    )
    zz=-(w2*xx+w3*yy+b)/w4
    ax.plot_surface(xx,yy,zz,alpha=0.3)

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Decision boundary: P(virginica) = 0.5")
    ax.legend()



# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    sepal_widths=np.linspace(X[:,0].min(),X[:,0].max(),11)
    petal_lengths=np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    petal_widths=np.linspace(X[:, 2].min(), X[:, 2].max(), 11)
    xx,yy,zz=np.meshgrid(sepal_widths,petal_lengths,petal_widths)
    probes=np.column_stack((xx.ravel(),yy.ravel(),zz.ravel()))
    p=model.predict_proba(probes)
    p_virginica=p[:,1]
    points=ax.scatter(
        probes[:,0],probes[:,1],probes[:,2],
        c=p_virginica,
        vmin=0,vmax=1
    )
    ax.figure.colorbar(points,ax=ax,label="p(virginica)",pad=0.1)

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    
    


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    W,b=state
    xx,yy,grid_scaled=grid
    scores=grid_scaled@W+b
    region=scores.argmax(axis=1).reshape(shape)
    ax.clear()
    colors = ["#2671b8", "#d66c1c", "#23856d"]
    ax.contourf(xx,yy,region,levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=ListedColormap(colors), alpha=0.30,)
    for label, species in enumerate(["setosa", "versicolor", "virginica"]):
        flowers=X[y==label]
        ax.scatter(
            flowers[:, 0], flowers[:, 1],
            color=colors[label], 
            label=species,
        )

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.legend(loc="upper left")
