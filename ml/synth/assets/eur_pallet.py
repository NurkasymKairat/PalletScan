# Externally generated parametric EUR pallet asset, supplied by the team; kept unchanged below this line.
"""EUR pallet | Blender 4.3 | metres, Z up, X along 1200 mm.
blender -b -t 4 --factory-startup --python-exit-code 1 -P pallet.py -- --out pallet.blend
Optional: --variant mixed --seed 42 --layers epal paint snow dirt
          --defects '{"chip":1,"crack":2,"missing_board":4,"missing_block":5,"skew":9}'
Import and call build_pallet(variant, defects, seed) to replace only the generated
collection. CLI resets the scene in memory. No render. Run embedded text in the
editor to rebuild with defaults. Use set_layers(epal=True, dirt=True) or toggle
both collection visibility icons. set_variant("gray") preserves geometry.
Board indices 1..5 run from -Y to +Y, block IDs 1..9 run X first then Y.
True chooses a seeded target. False disables a defect. skew rotates about Z.
"""
import argparse, json, math, os, random, sys
from math import sin, cos, pi
import bpy
from mathutils import Vector

COL = "EUR_1200x800"
LAYERS = ('epal','paint','snow','dirt')
PALETTE = dict(fresh=('91643b','d7b27c','f6dfb4'),
               brown=('593419','a5713d','dba769'),
               gray=('403932','8d8578','c6c1b5'),
               black=('100e0c','302a25','60564b'))
VARIANTS = (*PALETTE,'mixed')
def rgb(s):
    return tuple((int(s[i:i+2],16)/255)**2.2 for i in (0,2,4))+(1.,)
def mat(name, color, rough=.77):
    m=bpy.data.materials.new('EUR | '+name)
    m['eur_generated']=True
    m.diffuse_color=rgb(color)
    m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=rgb(color)
    p.inputs['Roughness'].default_value=rough
    return m,p

def wood(key):
    colors=PALETTE[key]
    m,p=mat(key,colors[1])
    m['wood']=key
    tree=m.node_tree
    def plug(sock,v):
        if isinstance(v,bpy.types.NodeSocket): tree.links.new(v,sock)
        else: sock.default_value=v
    def node(kind,x,y,inputs=(),**props):
        n=tree.nodes.new('ShaderNode'+kind)
        n.location=(x,y)
        for k,v in props.items(): setattr(n,k,v)
        for i,v in enumerate(inputs): plug(n.inputs[i],v)
        return n
    def vec(op,x,y,a,b):
        return node('VectorMath',x,y,[a,b],operation=op).outputs[0]
    def calc(op,x,y,*ab):
        return node('Math',x,y,ab,operation=op).outputs[0]
    def noise(x,y,v,scale,detail):
        n=node('TexNoise',x,y,[v])
        n.inputs['Scale'].default_value=scale
        n.inputs['Detail'].default_value=detail
        n.inputs['Roughness'].default_value=.61
        return n.outputs[0]
    # Local X follows the fibres. Per-part offsets are stable across rebuilds.
    q=node('TexCoord',-2550,400).outputs['Object']
    off=node('ObjectInfo',-2550,0).outputs['Color']
    v=vec('ADD',-2300,400,q,off)
    warp=noise(-2090,850,vec('MULTIPLY',-2290,850,v,(.42,1,1)),16,4)
    w=vec('ADD',-1670,600,q,vec('MULTIPLY',-1880,670,warp,(0,.012,.009)))
    # Eccentric cylindrical shells intersect the end faces in annual rings.
    center=vec('MULTIPLY',-2070,120,off,(0,.046,.038))
    radius=vec('SUBTRACT',-1460,600,w,center)
    radial=vec('MULTIPLY',-1260,600,radius,(0,1,1.08))
    length=node('VectorMath',-1050,600,[radial],operation='LENGTH').outputs['Value']
    phase=calc('MULTIPLY',-850,600,length,1500)
    wave=calc('SINE',-650,600,phase)
    ring=calc('MULTIPLY',-450,600,wave,.085)
    fibre=noise(-1470,100,vec('MULTIPLY',-1670,100,v,(11,550,580)),1,3)
    streak=noise(-1470,-340,vec('MULTIPLY',-1670,-340,v,(3,72,82)),1,5)
    wear=noise(-1470,-780,v,7,5)
    a=calc('MULTIPLY',-1200,80,fibre,.62)
    b=calc('MULTIPLY',-1200,-300,streak,.54)
    c=calc('MULTIPLY',-1200,-700,wear,.52)
    ab=calc('ADD',-960,-160,a,b)
    base=calc('ADD',-740,-160,ab,c)
    tint=calc('MULTIPLY',-740,-500,off,.24)
    value=calc('ADD',-490,-120,base,tint)
    grain=calc('ADD',-260,180,value,ring)
    ramp=node('ValToRGB',90,230,[calc('MULTIPLY',-80,400,grain,.75)])
    r=ramp.color_ramp
    r.elements[0].position=.4425
    r.elements[1].position=.93
    r.elements.new(.713)
    for e,col in zip(r.elements,colors): e.color=rgb(col)
    plug(p.inputs['Base Color'],ramp.outputs[0])
    bump=node('Bump',10,-200)
    bump.inputs['Strength'].default_value=.54
    bump.inputs['Distance'].default_value=.00085
    plug(bump.inputs['Height'],grain)
    plug(p.inputs['Normal'],bump.outputs[0])
    p.location=(340,220)
    tree.nodes.get('Material Output').location=(690,220)
    return m

def collection(name,parent):
    c=bpy.data.collections.new(name)
    parent.children.link(c)
    return c
def mesh(name,verts,faces,parent,col,material,bevel=0):
    data=bpy.data.meshes.new(name)
    data.from_pydata([tuple(i*.001 for i in pt) for pt in verts],[],faces)
    data.update()
    ob=bpy.data.objects.new(name,data)
    col.objects.link(ob)
    ob.parent=parent
    data.materials.append(material)
    if bevel:
        b=ob.modifiers.new('Worn edges','BEVEL')
        b.width=bevel*.001
        b.segments=3
        b.harden_normals=True
        ob.modifiers.new('Face normals','WEIGHTED_NORMAL')
    return ob

def solid(v,f,outline,low,high):
    n=len(outline)
    i=len(v)
    for z in (low,high): v.extend((x,y,z) for x,y in outline)
    f.extend([tuple(reversed(range(i,i+n))),tuple(range(i+n,i+2*n))])
    for j in range(n):
        a=i+j
        b=i+(j+1)%n
        f.append((a,b,b+n,a+n))

def plank(name,L,W,H,xyz,parent,col,m,rng,chip=False,crack=False):
    x,y=L/2,W/2
    outline=[(-x,-y),(x,-y)]
    if crack:
        shift=rng.uniform(-7,7)
        line=[(x-u,shift+d) for u,d in [(0,0),(36,1),(71,-2),(105,0),(149,-3),(195,-2)]]
        widths=[2.7,1.9,1.5,1.2,.65,0]
        outline.extend((a,b-t) for (a,b),t in zip(line,widths))
        outline.extend((a,b+t) for (a,b),t in reversed(list(zip(line,widths))[:-1]))
    outline.append((x,y))
    if chip:
        outline.extend([(-x+92,y),(-x+38,y-10),(-x+53,y-14),(-x+21,y-18),
                        (-x+29,y-23),(-x,y-34)])
    else: outline.append((-x,y))
    v,f=[],[]
    solid(v,f,outline,-H/2,H/2)
    o=mesh(name,v,f,parent,col,m,.49 if chip or crack else rng.uniform(1.15,1.85))
    o.location=Vector(xyz)*.001
    o.color=(*(rng.uniform(.12,.88) for _ in range(3)),1)
    o['size_mm']=[float(L),float(W),float(H)]
    return o

def nails(board,width,col,m,r):
    v,f=[],[]
    for center in (-527.5,0,527.5):
        for k in (-1,0,1) if width==145 else (-1,1):
            x=center+(-24 if k==0 else k*30)+r.uniform(-4,4)
            y=(20 if k==0 else k*(width/2-26))+r.uniform(-3,3)
            rad=r.uniform(3.6,4.35)
            solid(v,f,[(x+rad*cos(i*pi/10),y+rad*sin(i*pi/10)) for i in range(20)],10.3,10.98)
    ob=mesh('fasteners_'+board.name,v,f,board,col,m,.055)
    ob.pass_index=board.pass_index
    # Cut shallow seats after rounding the edges. Avoid coincident metal and timber.
    cutter=mesh('Seat tool',[(x,y,11.5 if z>10.5 else 10.55) for x,y,z in v],f,board,col,m)
    mod=board.modifiers.new('Nail seats','BOOLEAN')
    mod.operation='DIFFERENCE'
    mod.solver='EXACT'
    mod.object=cutter
    bpy.context.view_layer.update()
    ev=board.evaluated_get(bpy.context.evaluated_depsgraph_get())
    result=bpy.data.meshes.new_from_object(ev)
    old=board.data
    board.modifiers.clear()
    board.data=result
    bpy.data.meshes.remove(old)
    result.name=board.name
    tmp=cutter.data
    bpy.data.objects.remove(cutter,do_unlink=True)
    bpy.data.meshes.remove(tmp)

def brand(block,side,col,m):
    # Vector stamp in block-local XZ. Flip horizontal axis on the far face.
    v,f=[],[]
    def poly(coords):
        f.append(tuple(range(len(v),len(v)+len(coords))))
        v.extend((-side*x,side*49.95,z) for x,z in coords)
    for i in range(96):
        a,b=i*pi/48,(i+1)*pi/48
        poly([(52*cos(a),29*sin(a)),(52*cos(b),29*sin(b)),
              (48*cos(b),25*sin(b)),(48*cos(a),25*sin(a))])
    def stroke(a,b,t=4.3):
        x,z=a
        u,w=b
        d=math.hypot(u-x,w-z)
        h,k=(z-w)*t/(2*d),(u-x)*t/(2*d)
        poly([(x-h,z-k),(u-h,w-k),(u+h,w+k),(x+h,z+k)])
    for x in (-34,-15,25): stroke((x,-13),(x,13))
    for z in (-11,0,11): stroke((-32,z),(-21,z))
    for z in (0,11): stroke((-13,z),(-5,z))
    for i in range(16):
        a,b=(i-8)*pi/16,(i-7)*pi/16
        poly([(-5+r*cos(t),5.5+r*sin(t)) for r,t in [(7.65,a),(7.65,b),(3.35,b),(3.35,a)]])
    stroke((2,-12),(9,12))
    stroke((11,12),(18,-12))
    stroke((6,-4),(14,-4),3.6)
    stroke((27,-11),(37,-11))
    mesh('EPAL_'+block.name,v,f,block,col,m).pass_index=block.pass_index

def recess(o,axis,sign,depth):
    # Inset face with a narrow rim. Retain full nominal outer dimensions.
    import bmesh
    bm=bmesh.new()
    bm.from_mesh(o.data)
    face=max(bm.faces,key=lambda f:sign*f.normal[axis])
    bmesh.ops.inset_individual(bm,faces=[face],thickness=.005,depth=0)
    bmesh.ops.inset_individual(bm,faces=[face],thickness=.003,depth=-depth)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()

def patches(o,col,m,r,kind,width,side=1):
    v,f=[],[]
    snow=kind=='snow'
    paint=kind=='paint'
    count=6 if snow else 24 if paint else 65
    for j in range(count):
        if paint:
            x,y=r.uniform(-35,35),r.uniform(-18,18)
            a=r.uniform(12,28) if j<3 else r.uniform(.9,6)
            b=a*r.uniform(.35,.85)
        elif snow:
            x,y=-450+j*164+r.uniform(-20,20),r.uniform(-7,7)
            a,b=r.uniform(75,135),width*r.uniform(.25,.38)
        else:
            x,y=r.uniform(-540,540),r.uniform(-.31,.31)*width
            a=r.uniform(3,43)
            b=min(width*.145,a*r.uniform(.25,.7))
        h=r.uniform(5,15) if snow else r.uniform(.09,.24) if paint else r.uniform(.4,2.5)
        def point(u,w,t):
            if paint: return (-side*u,side*(width/2+t+.065),w)
            return (u,side*w,side*(11+t))
        start=len(v)
        v.append(point(x,y,h))
        n=48 if snow else 16
        steps=8 if snow else 2
        radii=[r.uniform(.73,1.14) for _ in range(n)]
        for k in range(1,steps+1):
            for i in range(n):
                theta=2*pi*i/n
                dist=k/steps*radii[i]
                z=h*(1-(k/steps)**3)**.6*r.uniform(.82,1.13) if k<steps else -.19
                v.append(point(x+a*cos(theta)*dist,y+b*sin(theta)*dist,z))
            for i in range(n):
                u=start+1+(k-1)*n+i
                w=start+1+(k-1)*n+(i+1)%n
                f.append((start,u,w) if k==1 else (u-n,u,w,w-n))
        f.append(tuple(reversed(range(len(v)-n,len(v)))))
    obj=mesh(kind+'_'+o.name,v,f,o,col,m)
    obj.pass_index=o.pass_index
    if snow:
        for face in obj.data.polygons: face.use_smooth=True

def set_layers(**states):
    for name,enabled in states.items():
        if name not in LAYERS: raise ValueError(name)
        c=bpy.data.collections[COL].children['EUR | '+name]
        c.hide_render=c.hide_viewport=not enabled
    bpy.context.view_layer.update()

def set_variant(material_variant):
    if material_variant not in VARIANTS: raise ValueError(VARIANTS)
    col=bpy.data.collections[COL]
    mats={m['wood']:m for m in bpy.data.materials if m.get('wood')}
    for o in col.all_objects:
        if 'mixed_wood' in o:
            o.data.materials[0]=mats[o['mixed_wood'] if material_variant=='mixed' else material_variant]
    col.objects[0]['variant']=material_variant
    bpy.context.view_layer.update()

def clear_asset():
    old=bpy.data.collections.get(COL)
    if not old: return
    if not old.get('eur_generated'): raise ValueError('Collection name in use')
    for obj in list(old.all_objects):
        data=obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        if data and not data.users: bpy.data.meshes.remove(data)
    for c in list(old.children): bpy.data.collections.remove(c)
    bpy.data.collections.remove(old)
    for m in list(bpy.data.materials):
        if m.get('eur_generated') and m.users==int(m.use_fake_user):
            bpy.data.materials.remove(m)

def build_pallet(material_variant='mixed',defects=None,seed=42):
    """Return the parent Empty. Optional defects dict maps keys to True or 1-based IDs."""
    if material_variant not in VARIANTS: raise ValueError(VARIANTS)
    def rng(tag): return random.Random(str(seed)+'/'+tag)
    d=dict(defects or {})
    keys=('missing_board','missing_block','chip','crack','skew')
    if set(d)-set(keys): raise ValueError(keys)
    for key in keys:
        ids=list(range(1,10 if key in ('missing_block','skew') else 6))
        if key in ('chip','crack','skew'):
            missing=d['missing_block' if key=='skew' else 'missing_board']
            if missing: ids.remove(missing)
        val=d.get(key,False)
        if val is True: val=rng(key).choice(ids)
        if val and (type(val)!=int or val not in ids): raise ValueError((key,ids))
        d[key]=val or 0
    clear_asset()
    scene=bpy.context.scene
    scene.unit_settings.system='METRIC'
    scene.unit_settings.scale_length=1
    scene.unit_settings.length_unit='MILLIMETERS'
    scene.render.engine='CYCLES'
    scene.cycles.device='CPU'
    col=collection(COL,scene.collection)
    col['eur_generated']=True
    root=bpy.data.objects.new('EUR_origin',None)
    col.objects.link(root)
    root.empty_display_size=.06
    root['seed']=seed
    root['defects']=json.dumps(d)
    parts=collection('EUR | Timber',col)
    steel=collection('EUR | Nails',col)
    layers={k:collection('EUR | '+k,col) for k in LAYERS}
    woods={k:wood(k) for k in PALETTE}
    for m in woods.values(): m.use_fake_user=True
    iron,p=mat('Oxidized steel','5c4d40',.54)
    p.inputs['Metallic'].default_value=.72
    ink=mat('Burn mark','382116')[0]
    snow=mat('Snow','e7eff5',.92)[0]
    mud=mat('Soil','493424',.97)[0]
    paints=[mat(k,c)[0] for k,c in zip(('red','green','blue'),('a43626','29704c','245788'))]
    replaced=rng('repair').sample([i for i in range(1,6) if i!=d['missing_board']],2)
    def part(name,idx,size,pos,chip=False,crack=False):
        o=plank(name,*size,pos,root,parts,woods['brown'],rng(name),chip,crack)
        o.pass_index=idx
        o['mixed_wood']='fresh' if idx in replaced else rng(name+'age').choice(['brown','gray','brown','gray','black'])
        return o
    xs=(-527.5,0,527.5)
    for i,(y,w) in enumerate(zip((-327.5,-163.75,0,163.75,327.5),(145,100,145,100,145)),1):
        if i==d['missing_board']: continue
        o=part('deck_board_'+str(i),i,(1200,w,22),(0,y,133),i==d['chip'],i==d['crack'])
        nails(o,w,steel,iron,rng(o.name+'n'))
        patches(o,layers['snow'],snow,rng(o.name+'s'),'snow',w)
    for i,x in enumerate(xs,1):
        o=part('cross_board_'+str(i),5+i,(800,145,22),(x,0,111))
        o.rotation_euler.z=pi/2
    names=['corner_1','mid_1','corner_2','mid_2','center','mid_3','corner_3','mid_4','corner_4']
    for j,(y,w) in enumerate([(-350,100),(0,145),(350,100)]):
        base=part('bottom_board_'+str(j+1),18+j,(1200,w,22),(0,y,11))
        patches(base,layers['dirt'],mud,rng(base.name),'dirt',w,-1)
        for k,x in enumerate(xs):
            i=3*j+k+1
            if i==d['missing_block']: continue
            o=part('block_'+names[i-1],8+i,(145,w,78),(x,y,61))
            o['block_id']=i
            if i==d['skew']: o.rotation_euler.z=math.radians(rng('angle').choice([-14,12]))
            if j!=1:
                side=j-1
                if k!=1:
                    recess(o,1,side,.00012)
                    brand(o,side,layers['epal'],ink)
                patches(o,layers['paint'],paints[k],rng(o.name+'p'),'paint',w,side)
    set_variant(material_variant)
    set_layers(epal=True,paint=False,snow=False,dirt=False)
    return root

def main():
    if not bpy.app.background:
        build_pallet()
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',default='mixed',choices=VARIANTS)
    parser.add_argument('--defects',type=json.loads,default={})
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--layers',nargs='*',choices=LAYERS,default=['epal'])
    parser.add_argument('--out',default='pallet.blend')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    src=os.path.abspath(__file__)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root=build_pallet(args.variant,args.defects,args.seed)
    set_layers(**{k:k in args.layers for k in LAYERS})
    doc=bpy.data.texts.load(src)
    doc.filepath=''
    doc.use_fake_user=True
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                s=area.spaces.active
                s.region_3d.view_distance=1.85
                s.region_3d.view_location=(0,0,.072)
                s.region_3d.view_rotation=Vector((-.85,1.6,-.78)).to_track_quat('-Z','Y')
                s.overlay.show_overlays=False
                s.shading.color_type='MATERIAL'
                s.shading.show_cavity=True
                s.shading.cavity_type='BOTH'
            elif area.type=='TEXT_EDITOR': area.spaces.active.text=doc
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out),compress=True)

if __name__=='__main__': main()
