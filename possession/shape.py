"""Team-relative movement, spatial spread and ball-player interaction at 5 Hz."""
import warnings
import numpy as np
from features import geometry, shift


def shape_features(ball, players, teams, pitch):
    base = geometry(ball, players, teams, pitch)
    # Symmetric finite differences over 0.8 seconds reduce position jitter.
    vel = (shift(players, 2)-shift(players, -2))/.8
    bvel = (shift(ball, 1)-shift(ball, -1))/.4
    by_team = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centers = [np.nanmedian(players[:,teams == t,0],axis=1) for t in (0,1)]
        orientation = np.sign(np.nanmedian(centers[1]-centers[0]))
        if not np.isfinite(orientation):
            orientation = 0.
        for side in (0,1):
            xy = players[:,teams == side]
            v = vel[:,teams == side]
            sign = orientation*(1-2*side)
            rel = xy-ball[:,None]
            dist = np.linalg.norm(rel,axis=2)
            speed = np.linalg.norm(v,axis=2)
            near = np.argmin(np.where(np.isfinite(dist),dist,np.inf),axis=1)
            ix = np.arange(len(ball))
            near_dist = dist[ix,near]
            near_v = np.where(np.isfinite(near_dist[:,None]),v[ix,near],np.nan)
            closing = np.sum((bvel[:,None]-v)*rel,axis=2)/np.maximum(dist,.25)
            # Potential receiving options around the observed ball and 0.4 s ahead.
            ahead = ball+.4*bvel
            projected = np.linalg.norm(xy+.4*v-ahead[:,None],axis=2)
            bounds = np.nanquantile(xy,[.15,.85],axis=1)
            low,high = bounds
            mean = np.nanmean(xy,axis=1)
            visible = np.isfinite(xy[:,:,0]).sum(axis=1)
            def nearby(radius):
                return np.where(np.isfinite(near_dist),(dist<radius).sum(axis=1),np.nan)
            by_team.append([
                (high[:,0]-low[:,0]),(high[:,1]-low[:,1]),visible,
                sign*mean[:,0],sign*np.nanmean(v[:,:,0],axis=1),
                np.nanmean(np.minimum(speed,12.),axis=1),
                sign*(ball[:,0]-mean[:,0]),abs(ball[:,1]-mean[:,1]),
                nearby(4.),nearby(9.),nearby(18.),
                np.linalg.norm(near_v-bvel,axis=1),closing[ix,near],
                np.nanmin(projected,axis=1),sign*bvel[:,0],
                sign*near_v[:,0],np.linalg.norm(near_v,axis=1)])
    # Adjacent pairs always represent home, away; swap() mirrors them together.
    pairs = [a for pair in zip(*by_team) for a in pair]
    return np.column_stack([base,*pairs]).astype(np.float32)
