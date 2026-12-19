"""1100 shadow lookup and an offline reverse-Z triangle depth rasterizer.

No capture assets or scene-fitting constants are distributed here. A caller
must supply measured matrices, formats and raster states explicitly.
"""
import numpy as np


def compare_linear(image, uv, reference):
    """D3D comparison-Less, bilinear comparison results, ClampEdge."""
    h, w = image.shape
    xy = np.asarray(uv) * (w, h) - .5
    base = np.floor(xy).astype(np.int64)
    fraction = xy - base
    result = np.zeros(np.shape(reference), dtype=np.float64)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x = np.clip(base[..., 0] + dx, 0, w - 1)
        y = np.clip(base[..., 1] + dy, 0, h - 1)
        weight = (fraction[..., 0] if dx else 1 - fraction[..., 0])
        weight = weight * (fraction[..., 1] if dy else 1 - fraction[..., 1])
        result += weight * (reference < image[y, x])
    return result


def lookup(maps, projected, world_game_xy, view_depth, splits,
           receive=1., cloud=1., exposure=.84):
    """1100 three-cascade filter, selection and fade; alpha is unrelated."""
    jitter = np.mod((np.asarray(world_game_xy) - .5) * .5, 1.) > .25
    jx = jitter[..., 0].astype(float)
    count = jitter.sum(-1)
    jy = np.where(count > 1.1, 0., count)
    results = []
    for cascade, clip in enumerate(projected):
        p = clip[..., :3] / clip[..., 3:4]
        uv = p[..., :2] * (.5, -.5) + .5
        z = p[..., 2]
        if cascade < 2:
            offsets = ((jx-1.5, jy+.5), (jx+.5, jy+.5),
                       (jx-1.5, jy-1.5), (jx+.5, jy-1.5))
            value = sum(compare_linear(maps[cascade], uv + np.stack(t, -1)/2048., z)
                        for t in offsets) * .25
        else:
            value = compare_linear(maps[cascade], uv, z)
        lit = 1. - value
        if cascade:
            valid = ((uv >= 0.) & (uv <= 1.)).all(-1) & (z < 1.)
            lit = np.where(valid, lit, 1.)
        start, end = splits[cascade:cascade+2] if cascade < 2 else splits[2:4]
        fade = np.clip((view_depth-start)/max(end-start, 1e-12), 0., 1.)**2.2
        if (cascade == 0 and splits[2] == 0.) or (cascade == 1 and splits[3] == 0.) or cascade == 2:
            lit = lit + fade * (1.-lit)
        results.append(lit)
    d = np.asarray(view_depth)
    selected = np.where(d < splits[0], 1.,
                        np.where(d < splits[1], results[0],
                                 np.where(d < splits[2], results[1],
                                          results[2] if splits[3] > 0 else 1.)))
    selected = 1. + receive * (selected - 1.)
    return selected * (1. - (1.-cloud)*(1.-np.clip(exposure*.1, 0., 1.)))


def rasterize(depth, clip, uv, triangles, alpha, cutoff, cull_front,
              depth_bias, slope_bias, depth_bits):
    """Offline triangle rasterizer, not a replacement for D3D raster rules.

    Reverse-Z max writes, measured bias and source alpha test are applied.
    Edge coverage and implicit texture LOD can differ from D3D hardware.
    This limitation is kept explicit rather than fitting a cosmetic bias.
    """
    size = depth.shape[0]
    assert np.allclose(clip[:, 3], 1.), "Only measured orthographic profiles supported"
    p = clip[:, :3].copy()
    p[:, :2] = (p[:, :2]*(.5, -.5)+.5)*size
    for indices in triangles:
        q = p[indices]
        a, b, c = q
        det = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(det) < 1e-10 or (cull_front and det < 0.):
            continue
        lo = np.maximum(np.ceil(q[:, :2].min(0)-.5).astype(int), 0)
        hi = np.minimum(np.floor(q[:, :2].max(0)-.5).astype(int), size-1)
        if np.any(hi < lo):
            continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0]+1)+.5,
                           np.arange(lo[1], hi[1]+1)+.5)
        u = ((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/det
        v = ((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/det
        valid = (u >= 0.) & (v >= 0.) & (u+v <= 1.)
        z = a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
        zx = ((b[2]-a[2])*(c[1]-a[1])-(c[2]-a[2])*(b[1]-a[1]))/det
        zy = ((b[0]-a[0])*(c[2]-a[2])-(c[0]-a[0])*(b[2]-a[2]))/det
        if depth_bits == 32:
            exponent = np.floor(np.log2(max(abs(q[:, 2]).max(), 1e-30)))
            unit = 2.**(exponent-23)
        else:
            unit = 1./(2.**depth_bits-1.)
        z = np.clip(z+depth_bias*unit+slope_bias*max(abs(zx), abs(zy)), 0., 1.)
        if depth_bits != 32:
            z = np.round(z*(2**depth_bits-1))/(2**depth_bits-1)
        if alpha is not None:
            tex = uv[indices]
            sample = tex[0]+u[..., None]*(tex[1]-tex[0])+v[..., None]*(tex[2]-tex[0])
            # Original diffuse alpha, bilinear base mip. Implicit LOD is
            # explicitly not claimed to match the hardware caster sampler.
            ah, aw = alpha.shape
            xy = np.mod(sample, 1.)*(aw, ah)-.5
            ij = np.floor(xy).astype(int)
            f = xy-ij
            sampled = np.zeros(x.shape)
            for dx, dy in ((0,0),(1,0),(0,1),(1,1)):
                weight = (f[...,0] if dx else 1-f[...,0])*(f[...,1] if dy else 1-f[...,1])
                sampled += weight*alpha[(ij[...,1]+dy)%ah,(ij[...,0]+dx)%aw]
            valid &= sampled >= cutoff
        region = depth[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        np.maximum(region, np.where(valid,z,0.), out=region)
