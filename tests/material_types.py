# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

# Materials which the smoke tests do not cover, with the internal renderer and with the extension:
# blender -b --factory-startup --python material_types.py -- internal|external <library> <output directory> [<parameters>]

import bpy, sys, os, numpy as np, math
a=sys.argv[sys.argv.index('--')+1:]   # internal|external, library path, out
kind=a[0]
import addon_utils
addon_utils.enable('cycles',default_set=True)
def setup():
    if kind=='internal':
        addon_utils.enable('anari',default_set=True); bpy.context.preferences.addons['anari'].preferences.library_search_paths='F:/work/anari/install/bin'
        import _cycles; return 'ANARI',[d[0] for d in _cycles.anari_devices() if d[2].startswith(a[1])][0]
    M='bl_ext.user_default.anari_render'; addon_utils.enable(M,default_set=True); bpy.context.preferences.addons[M].preferences.library_search_paths='F:/work/anari/install/bin'
    from bl_ext.user_default.anari_render import properties
    return 'ANARI_RENDER',[d.id for d in properties.available_devices() if d.name==a[1]][0]
ENGINE,DEV=setup()
def clear():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    for m in list(bpy.data.materials): bpy.data.materials.remove(m)
def mat(): 
    m=bpy.data.materials.new('M'); return m,m.node_tree,m.node_tree.nodes['Principled BSDF']
def base(cam=(0,-5,3.2)):
    clear(); s=bpy.context.scene
    c=bpy.data.objects.new('C',bpy.data.cameras.new('C')); s.collection.objects.link(c); c.location=cam
    from mathutils import Vector
    c.rotation_euler=(-Vector(cam)).to_track_quat('-Z','Y').to_euler(); s.camera=c
    l=bpy.data.objects.new('L',bpy.data.lights.new('L','SUN')); l.data.energy=3; l.rotation_euler=(0.8,0.2,0.3); s.collection.objects.link(l)
    return s
def grid(n=100): bpy.ops.mesh.primitive_grid_add(x_subdivisions=n,y_subdivisions=n,size=3); return bpy.context.object
def disp(method):
    s=base(); o=grid(); m,t,b=mat(); m.displacement_method=method
    n=t.nodes.new('ShaderNodeTexWave'); n.inputs['Scale'].default_value=1.0; d=t.nodes.new('ShaderNodeDisplacement'); d.inputs['Scale'].default_value=0.5
    t.links.new(n.outputs['Fac'],d.inputs['Height']); t.links.new(d.outputs[0],t.nodes['Material Output'].inputs['Displacement']); o.data.materials.append(m)
def adaptive():
    s=base(); bpy.ops.mesh.primitive_plane_add(size=3); o=bpy.context.object; m,t,b=mat(); m.displacement_method='DISPLACEMENT'
    n=t.nodes.new('ShaderNodeTexWave'); n.inputs['Scale'].default_value=1.0; d=t.nodes.new('ShaderNodeDisplacement'); d.inputs['Scale'].default_value=0.5
    t.links.new(n.outputs['Fac'],d.inputs['Height']); t.links.new(d.outputs[0],t.nodes['Material Output'].inputs['Displacement']); o.data.materials.append(m)
    md=o.modifiers.new('S','SUBSURF'); md.subdivision_type='SIMPLE'; md.levels=md.render_levels=2; md.use_adaptive_subdivision=True
def attribute(kindname):
    s=base(); m,t,b=mat(); n=t.nodes.new('ShaderNodeAttribute'); n.attribute_type=kindname; n.attribute_name='col'
    t.links.new(n.outputs['Color'],b.inputs['Base Color'])
    if kindname=='OBJECT':
        bpy.ops.mesh.primitive_cube_add(size=1.5); o=bpy.context.object; o['col']=(0.1,0.8,0.2); o.data.materials.append(m)
    else:
        bpy.ops.mesh.primitive_cube_add(size=.4); cu=bpy.context.object; cu.data.materials.append(m); cu.location=(50,0,0)
        g=bpy.data.node_groups.new('G','GeometryNodeTree'); g.interface.new_socket('G',in_out='OUTPUT',socket_type='NodeSocketGeometry'); N=g.nodes
        ou=N.new('NodeGroupOutput'); gr=N.new('GeometryNodeMeshGrid'); gr.inputs['Vertices X'].default_value=4; gr.inputs['Vertices Y'].default_value=4; gr.inputs['Size X'].default_value=3; gr.inputs['Size Y'].default_value=3
        ip=N.new('GeometryNodeInstanceOnPoints'); oi=N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value=cu; st=N.new('GeometryNodeStoreNamedAttribute'); st.data_type='FLOAT_COLOR'; st.domain='INSTANCE'; st.inputs['Name'].default_value='col'
        rv=N.new('FunctionNodeRandomValue'); rv.data_type='FLOAT_VECTOR'
        g.links.new(gr.outputs[0],ip.inputs['Points']); g.links.new(oi.outputs['Geometry'],ip.inputs['Instance']); g.links.new(ip.outputs[0],st.inputs['Geometry']); g.links.new(rv.outputs[0],st.inputs['Value']); g.links.new(st.outputs[0],ou.inputs[0])
        bpy.ops.mesh.primitive_plane_add(); h=bpy.context.object; md=h.modifiers.new('G','NODES'); md.node_group=g
def objinfo():
    s=base(); m,t,b=mat(); n=t.nodes.new('ShaderNodeObjectInfo'); t.links.new(n.outputs['Random'],b.inputs['Base Color'])
    for i in range(6): bpy.ops.mesh.primitive_cube_add(size=.6,location=(i*.8-2,0,0)); bpy.context.object.data.materials.append(m)
def glass():
    s=base(); m,t,b=mat(); b.inputs['Transmission Weight'].default_value=1; b.inputs['Roughness'].default_value=0.1; bpy.ops.mesh.primitive_uv_sphere_add(radius=1); bpy.ops.object.shade_smooth(); bpy.context.object.data.materials.append(m)
def sss():
    s=base(); m,t,b=mat(); b.inputs['Subsurface Weight'].default_value=1; b.inputs['Subsurface Scale'].default_value=0.3; bpy.ops.mesh.primitive_uv_sphere_add(radius=1); bpy.ops.object.shade_smooth(); bpy.context.object.data.materials.append(m)
def coat():
    s=base(); m,t,b=mat(); b.inputs['Coat Weight'].default_value=1; b.inputs['Sheen Weight'].default_value=.5; b.inputs['Thin Film Thickness'].default_value=400; bpy.ops.mesh.primitive_uv_sphere_add(radius=1); bpy.ops.object.shade_smooth(); bpy.context.object.data.materials.append(m)
def multi():
    s=base(); bpy.ops.mesh.primitive_cube_add(size=1.5); o=bpy.context.object
    for i in range(6): m,t,b=mat(); b.inputs['Base Color'].default_value=(i%2,i/5,1-i/5,1); o.data.materials.append(m); o.data.polygons[i].material_index=i
def bump():
    s=base(); o=grid(2); m,t,b=mat(); n=t.nodes.new('ShaderNodeTexNoise'); bp=t.nodes.new('ShaderNodeBump'); t.links.new(n.outputs[0],bp.inputs['Height']); t.links.new(bp.outputs[0],b.inputs['Normal']); o.data.materials.append(m)
def meshvol():
    s=base(); m,t,b=mat(); v=t.nodes.new('ShaderNodeVolumePrincipled'); v.inputs['Density'].default_value=2; o=t.nodes['Material Output']; t.nodes.remove(b); t.links.new(v.outputs[0],o.inputs['Volume']); bpy.ops.mesh.primitive_cube_add(size=1.5); bpy.context.object.data.materials.append(m)
def uvmap2():
    s=base(); o=grid(2); m,t,b=mat(); o.data.uv_layers.new(name='Second'); u=o.data.uv_layers['Second'].data
    for i,d in enumerate(u): d.uv=(d.uv[0]*3,d.uv[1]*3)
    n=t.nodes.new('ShaderNodeUVMap'); n.uv_map='Second'; c=t.nodes.new('ShaderNodeTexChecker'); c.inputs['Scale'].default_value=2; t.links.new(n.outputs[0],c.inputs['Vector']); t.links.new(c.outputs[0],b.inputs['Base Color']); o.data.materials.append(m)
T={'bump':bump,'true displacement':lambda:disp('DISPLACEMENT'),'displacement+bump':lambda:disp('BOTH'),'displacement as bump':lambda:disp('BUMP'),'adaptive subdivision':adaptive,'object attribute':lambda:attribute('OBJECT'),'instancer attribute':lambda:attribute('INSTANCER'),'object info random':objinfo,'glass':glass,'subsurface':sss,'coat sheen thin film':coat,'multiple materials':multi,'mesh volume':meshvol,'second uv map':uvmap2}
s=bpy.context.scene; s.render.resolution_x=160; s.render.resolution_y=120; s.render.image_settings.file_format='OPEN_EXR'; s.cycles.samples=48; s.cycles.use_denoising=False; s.cycles.device='CPU'; s.cycles.use_adaptive_sampling=False
def render(e,p):
    s.render.engine=e
    if e!='CYCLES':
        g=s.anari if e=='ANARI' else s.anari_render; g.device_id=DEV; g.device_parameters=a[3] if len(a)>3 else ''
    s.render.filepath=p; bpy.ops.render.render(write_still=True); i=bpy.data.images.load(p,check_existing=False); w,h=i.size; x=np.empty(w*h*4,np.float32); i.pixels.foreach_get(x); bpy.data.images.remove(i); return x.reshape(h,w,4)[...,:3]
def blocks(x): y=x@np.array([.2126,.7152,.0722]); return y.reshape(15,8,20,8).mean(axis=(1,3))
os.makedirs(a[2],exist_ok=True)
for k,f in T.items():
    try:
        f(); p=a[2]+'/'+k.replace(' ','_'); r=render('CYCLES',p+'_ref.exr'); x=render(ENGINE,p+'.exr'); R=blocks(r);X=blocks(x)
        print('MT %-24s ratio %.3f diff %.3f'%(k,X.mean()/max(R.mean(),1e-9),np.sqrt(((X-R)**2).mean())/max(R.mean(),1e-9)),flush=True)
    except Exception as e: print('MT %-24s EXC %s'%(k,str(e)[:120]),flush=True)
