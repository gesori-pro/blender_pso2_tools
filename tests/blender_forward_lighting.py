"""GPU regression for the 1100 forward cube BRDF; no game assets required."""
import bpy,sys,json,math,traceback,os
from pathlib import Path
import numpy as np
p=Path(os.environ['PSO2_FORWARD_TEST_OUTPUT']);p.mkdir(parents=True,exist_ok=True);r={}
try:
 mod='bl_ext.user_default.pso2_tools';bpy.ops.preferences.addon_enable(module=mod);bpy.ops.wm.read_homefile(use_empty=True);probe=bpy.data.materials.new('Defaults');probe.use_nodes=True;fn=probe.node_tree.nodes.new('ShaderNodePso2ForwardLight');sn=probe.node_tree.nodes.new('ShaderNodePso2ShadowMap');assert fn.inputs['Indirect Specular'].default_value==1.;assert sn.inputs['Receive'].default_value==1.;assert sn.inputs['Cloud'].default_value==1.;gl=sys.modules[mod+'.shaders.game_lighting'];builder=sys.modules[mod+'.shaders.builder']
 for mip in range(9):
  im=bpy.data.images.new(gl.FORWARD_ENVIRONMENT_PREFIX+str(mip),1,1,float_buffer=True);im.colorspace_settings.name='Non-Color';im.pixels[:]=tuple(np.array([.2,.4,.6])*(1+mip*.1))+(1,)
 s=bpy.context.scene;s.render.engine='BLENDER_EEVEE';s.render.resolution_x=s.render.resolution_y=32;s.render.resolution_percentage=100;s.render.image_settings.file_format='OPEN_EXR';s.render.image_settings.color_depth='32';s.view_settings.view_transform='Standard';s.world=bpy.data.worlds.new('black');s.world.use_nodes=True;s.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=0
 bpy.ops.mesh.primitive_plane_add(size=4);plane=bpy.context.object;bpy.ops.object.camera_add(location=(0,0,2));s.camera=bpy.context.object;s.camera.data.type='ORTHO';s.camera.data.ortho_scale=2;rows=[]
 for rough in (.2,.65,1.):
  m=bpy.data.materials.new('BRDF '+str(rough));m.use_nodes=True;t=m.node_tree;t.nodes.clear();b=builder.NodeTreeBuilder(t);e=gl.Expr(b);v=gl.forward_specular(e,e.const((0.,1.,0.)),e.const((math.sqrt(.75),.5,0.)),e.const(rough),e.const((.04,.1,.2)),e.const(.5),e.const(.8),e.const(1.))
  em=t.nodes.new('ShaderNodeEmission');out=t.nodes.new('ShaderNodeOutputMaterial');t.links.new(v.socket,em.inputs['Color']);t.links.new(em.outputs[0],out.inputs['Surface']);plane.data.materials.clear();plane.data.materials.append(m);s.render.filepath=str(p/f'brdf_{rough}.exr');bpy.ops.render.render(write_still=True);im=bpy.data.images.load(s.render.filepath,check_existing=False);px=np.array(im.pixels[:]).reshape(32,32,4)[16,16,:3]
  inv=1-rough;f0=np.array([.04,.1,.2]);f=np.minimum(f0*inv**.15+(np.maximum(inv,f0)-f0)*min((2*inv)**3,1)*2**(-.5*8.65617),.99);expected=np.array([.2,.4,.6])*(1+rough**.6*7.5*.1)*f*.8;error=float(abs(px-expected).max());assert error<.0005,(rough,px,expected,error);rows.append({'roughness':rough,'actual':px.tolist(),'expected':expected.tolist(),'max_error':error})
 r={'success':True,'cases':rows}
except:r={'success':False,'error':traceback.format_exc()}
(p/'brdf-test.json').write_text(json.dumps(r,indent=2));print(r)
assert r['success'], r.get('error')
