"""Node implementation of 1100's measured comparison shadow sampler."""
import bpy
from . import builder

IMAGE_PREFIX = "PSO2 Shadow Cascade "


def build_shadow_group(node_tree):
    from .game_lighting import Expr
    t = builder.NodeTreeBuilder(node_tree)
    gi = t.add_node(bpy.types.NodeGroupInput)
    go = t.add_node(bpy.types.NodeGroupOutput)
    t.new_input(bpy.types.NodeSocketVector, "Position")
    t.new_input(bpy.types.NodeSocketFloat, "View Depth")
    for i in range(4):
        t.new_input(bpy.types.NodeSocketFloat, f"Split {i}")
    for cascade in range(3):
        for row in range(3):
            t.new_input(bpy.types.NodeSocketVector, f"C{cascade} Row{row}")
            t.new_input(bpy.types.NodeSocketFloat, f"C{cascade} Offset{row}")
    for name, value in (("Enabled", 0.), ("Receive", 1.), ("Cloud", 1.), ("Exposure", .84)):
        t.new_input(bpy.types.NodeSocketFloat, name).default_value = value
    t.new_output(bpy.types.NodeSocketFloat, "Shadow")
    e = Expr(t)
    pos = e.v(gi.outputs["Position"])
    px, _, pz = e.split(pos)
    jx = e.gt(e._math("FRACT", e.mul(e.sub(px, .5), .5)), .25)
    jy = e.gt(e._math("FRACT", e.mul(e.sub(pz, .5), .5)), .25)
    count = e.add(jx, jy)
    jy = e.lerp(count, 0., e.gt(count, 1.1))
    depth = e.f(gi.outputs["View Depth"])
    splits = [e.f(gi.outputs[f"Split {i}"]) for i in range(4)]

    def compare(cascade, uv, z):
        # SampleCmp(linear) compares each neighbour BEFORE interpolation.
        # Interpolating depth and comparing once is not equivalent.
        x, y = uv
        tx = e.sub(e.mul(x, 2048.), .5)
        ty = e.sub(e.mul(y, 2048.), .5)
        ix, iy = e._math("FLOOR", tx), e._math("FLOOR", ty)
        fx, fy = e._math("FRACT", tx), e._math("FRACT", ty)
        result = e.const(0.)
        for dx, dy in ((0,0), (1,0), (0,1), (1,1)):
            image = e._node(bpy.types.ShaderNodeTexImage)
            image.image = bpy.data.images.get(IMAGE_PREFIX+str(cascade))
            image.interpolation = "Closest"
            image.extension = "EXTEND"
            u = e.div(e.add(ix, dx+.5), 2048.)
            v = e.sub(1., e.div(e.add(iy, dy+.5), 2048.))
            t.add_link(e.xyz(u, v, 0.).socket, image.inputs["Vector"])
            stored = e.split(e.v(image.outputs["Color"]))[0]
            compared = e._math("LESS_THAN", z, stored)
            weight = e.mul(fx if dx else e.sub(1.,fx), fy if dy else e.sub(1.,fy))
            result = e.add(result, e.mul(weight, compared))
        return result

    results = []
    for cascade in range(3):
        clip = [e.add(e.dot(pos, e.v(gi.outputs[f"C{cascade} Row{row}"])),
                      e.f(gi.outputs[f"C{cascade} Offset{row}"])) for row in range(3)]
        u, v, z = e.madd(clip[0], .5, .5), e.madd(clip[1], -.5, .5), clip[2]
        if cascade < 2:
            samples = []
            for dx,dy in ((-1.5,.5),(.5,.5),(-1.5,-1.5),(.5,-1.5)):
                samples.append(compare(cascade, (e.add(u,e.div(e.add(jx,dx),2048.)),
                                                   e.add(v,e.div(e.add(jy,dy),2048.))),z))
            lit = e.sub(1.,e.mul(e.add(e.add(samples[0],samples[1]),e.add(samples[2],samples[3])),.25))
        else:
            lit = e.sub(1.,compare(cascade,(u,v),z))
        if cascade:
            valid = e.mul(e.mul(e.sub(1.,e._math("LESS_THAN",u,0.)),e.sub(1.,e.gt(u,1.))),
                          e.mul(e.sub(1.,e._math("LESS_THAN",v,0.)),e.sub(1.,e.gt(v,1.))))
            valid = e.mul(valid,e._math("LESS_THAN",z,1.))
            lit = e.lerp(1.,lit,valid)
        fade = e.pow(e.sat(e.div(e.sub(depth,splits[cascade]),
                                 e.max(e.sub(splits[cascade+1],splits[cascade]),1e-12))),2.2)
        faded = e.lerp(lit,1.,fade)
        if cascade < 2:
            enabled = e._math("COMPARE",splits[cascade+2],0.,0.)
            lit = e.lerp(lit,faded,enabled)
        else:
            lit = faded
        results.append(lit)
    far = e.lerp(1.,results[2],e.gt(splits[3],0.))
    result = e.lerp(far,results[1],e._math("LESS_THAN",depth,splits[2]))
    result = e.lerp(result,results[0],e._math("LESS_THAN",depth,splits[1]))
    result = e.lerp(result,1.,e._math("LESS_THAN",depth,splits[0]))
    result = e.lerp(1.,result,e.f(gi.outputs["Receive"]))
    cloud = e.sub(1.,e.mul(e.sub(1.,e.f(gi.outputs["Cloud"])),
                           e.sub(1.,e.sat(e.mul(e.f(gi.outputs["Exposure"]),.1)))))
    result = e.lerp(1.,e.mul(result,cloud),e.f(gi.outputs["Enabled"]))
    t.add_link(result.socket,go.inputs["Shadow"])
