"""Viser tiles sampled from the compiled MuJoCo heightfield."""
import numpy as np


class TerrainView:
    def __init__(self, model):
        n = int(model.hfield_nrow[0])
        self.half = model.hfield_size[0, 0]
        self.step = 2 * self.half / (n - 1)
        self.z = model.hfield_data.reshape(n, n) * model.hfield_size[0, 2]
        self.tiles = {}

    def height(self, xy):
        ij = ((np.asarray(xy) + self.half) / self.step).clip(0, len(self.z)-1.001)
        i, j = np.moveaxis(ij.astype(int), -1, 0)
        x, y = np.moveaxis(ij - ij.astype(int), -1, 0)
        return (self.z[j, i] * (1-np.maximum(x, y)) + self.z[j+1, i+1] * np.minimum(x, y)
                + self.z[j, i+1] * np.maximum(x-y, 0) + self.z[j+1, i] * np.maximum(y-x, 0))

    def overview_offsets(self, positions, slots):
        # Snap the camera window to the same samples as the collision surface.
        anchors = np.rint(positions / self.step) * self.step
        result = slots.copy()
        result[:, :2] -= anchors
        result[:, 2] -= self.height(anchors)
        return result

    def hide(self, slot):
        if slot in self.tiles:
            for handle in self.tiles[slot][1]:
                handle.visible = False

    def patch(self, center, overview):
        stride = 1 if overview else round(4 / self.step)
        radius = round((1.25 if overview else 24) / self.step)
        x, y = np.rint((center + self.half) / (stride * self.step)).astype(int) * stride
        axis = np.arange(-radius, radius+1)
        j, i = np.meshgrid(axis + y, axis + x, indexing="ij")
        z = self.z[j.clip(0, len(self.z)-1), i.clip(0, len(self.z)-1)].copy()
        anchor = np.array([x*self.step-self.half, y*self.step-self.half, 0.])
        if overview:
            # Join the outermost display cells of independent worlds.
            anchor[2] = z[radius, radius]
            z -= anchor[2]
            z[[0,-1], :] = z[:, [0,-1]] = 0
        vertices = np.stack(((i-x)*self.step, (j-y)*self.step, z), -1).astype(np.float32)
        return anchor, vertices

    def show(self, server, slot, center, offset, overview):
        stride = self.step if overview else 4.
        key = (overview, *np.rint(center / stride), *offset)
        old = self.tiles.get(slot)
        if old and old[0] == key:
            for handle in old[1]:
                handle.visible = True
            return
        anchor, grid = self.patch(center, overview)
        position = anchor + offset
        n = len(grid)
        k = np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
        faces = np.stack((k,k+1,k+n+1,k,k+n+1,k+n),1).reshape(-1,3)
        # Keep vertex coordinates near zero for GPU precision. The parent
        # translation is shared by the graphite surface and both grid scales.
        path = f"/land/{slot}"
        handles = [server.scene.add_mesh_simple(path+"/ground", vertices=grid.reshape(-1,3),
            faces=faces, color=(41,48,57), position=position, flat_shading=False, side="double")]
        for major, color in [(False, (64,85,103)), (True, (111,151,179))]:
            ticks = np.rint(grid[:,0,1] / .25).astype(int)
            mask = (np.abs(grid[:,0,1] - ticks*.25) < .001) & ((ticks % 4 == 0) == major)
            lines = np.concatenate((grid[mask], grid.transpose(1,0,2)[mask]))
            segments = np.stack((lines[:,:-1], lines[:,1:]), axis=2).reshape(-1,2,3)
            segments[...,2] += .001
            handles.append(server.scene.add_line_segments(path+("/major" if major else "/minor"),
                points=segments, colors=color, line_width=1.2 if major else .65, position=position))
        self.tiles[slot] = key, handles
