# Externally generated parametric pallet asset (v3: adds 1200x1000 generic, wet / two_tone wood, broken_board, rotated_block, mud), supplied by the team; kept unchanged below this line.
"""v3 | Weathered pallets, metres, +Z up. Blender 4.x / Cycles CPU. No dependencies.
blender -b -t 8 --factory-startup --python-exit-code 1 -P pallet.py -- --out test.blend \
  --pallet-type generic --variant mixed --seed 38 --detail high --layers paint dirt \
  --defects '{"chip":1,"crack":2,"missing_block":4,"skew":8}'
build_pallet(material_variant, defects, seed, pallet_type='epal', detail='low', pressed_ratio=None)
replaces only the generated collection. Returns an Empty centred at floor level.
Names and block IDs are stable: X runs first, rows start at negative Y.
generic_1000 always spans 1000 mm. generic retains the v2 seed-dependent width.
pressed_ratio: None keeps the v2 selection, 0..1 rounds to the nearest block count.
Defects: chip, crack, broken_board, missing_board (1..deck_count),
missing_block, skew, rotated_block (1..9). Explicit rotation overrides skew.
A broken board retains its object name and contains two closed islands.
wet and two_tone switch in place. mud is a shader mask on blocks and runners.
Example: --pallet-type generic_1000 --variant wet --pressed-ratio .45 --layers dirt mud
True selects a valid seeded ID, False disables. set_variant('gray') and
set_layers(epal=True, paint=False, snow=False, dirt=True) affect the current asset.
size_mm is the stock size before edge loss, warp and rotation. root['size_mm']
is the nominal footprint and structural height. EPAL has a 144 mm datum.
Both levels generate the same timber; high adds nail heads and finer snow.
CLI resets the scene in memory. Running the embedded text rebuilds the asset.
"""
import argparse, json, math, os, random, sys
from math import sin, cos, pi
import bpy
from mathutils import Vector

COL = "EUR_1200x800"
LAYERS = ('epal','paint','snow','dirt','mud')
PALETTE = dict(fresh='e2ba85',brown='bb8654',gray='a89a88',black='4f4238',wet='63452f')
VARIANTS = (*PALETTE,'mixed','two_tone')

def rgb(s):
    return tuple((int(s[i:i+2],16)/255)**2.2 for i in (0,2,4))+(1.,)

def mat(name,color,rough=.94):
    label='EUR | v3 | '+name
    m=bpy.data.materials.get(label)
    if m and m.get('street_v3'):
        return m,m.node_tree.nodes.get('Principled BSDF')
    m=bpy.data.materials.new(label)
    m['street_v3']=True
    m.diffuse_color=rgb(color)
    m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=rgb(color)
    p.inputs['Roughness'].default_value=rough
    p.inputs['Specular IOR Level'].default_value=.16
    return m,p

def wood():
    """Shared tree. All fields are in piece space, including stains and saw cuts."""
    m,p=mat('Sawn and pressed timber','997e63')
    if m.get('built'): return m
    t=m.node_tree
    rows={}
    def plug(dst,v):
        if isinstance(v,bpy.types.NodeSocket): t.links.new(v,dst)
        else: dst.default_value=v
    def make(typ,inputs=(),label='',**props):
        n=t.nodes.new('ShaderNode'+typ)
        depth=1+max((int(v.node.location.x/245) for v in inputs
                     if isinstance(v,bpy.types.NodeSocket)),default=-1)
        n.location=(245*depth,-390*rows.get(depth,0))
        rows[depth]=rows.get(depth,0)+1
        for k,val in props.items(): setattr(n,k,val)
        for i,v in enumerate(inputs): plug(n.inputs[i],v)
        n.label=label
        return n
    def mathop(op,*v):
        return make('Math',v,operation=op).outputs[0]
    def mul(a,b): return mathop('MULTIPLY',a,b)
    def add(*vals):
        a=vals[0]
        for b in vals[1:]: a=mathop('ADD',a,b)
        return a
    def sub(a,b): return mathop('SUBTRACT',a,b)
    def ab(a): return mathop('ABSOLUTE',a)
    def mx(a,b): return mathop('MAXIMUM',a,b)
    def fade(x,a,b):
        n=make('MapRange',[x,a,b,0.,1.],clamp=True)
        return n.outputs[0]
    def vm(op,a,b): return make('VectorMath',[a,b],operation=op).outputs[0]
    def prod(a,b): return vm('MULTIPLY',a,b)
    def plus(a,b): return vm('ADD',a,b)
    def mix(a,b,f): return make('MixRGB',[f,a,b]).outputs[0]
    def split(a): return tuple(make('SeparateXYZ',[a]).outputs)
    def attr(key):
        return make('Attribute',attribute_type='GEOMETRY',attribute_name=key).outputs['Vector']
    def noise(a,scale,d,label):
        n=make('TexNoise',[prod(a,scale)],label)
        n.inputs['Scale'].default_value=1
        n.inputs['Detail'].default_value=d
        n.inputs['Roughness'].default_value=.64
        return n.outputs[0]
    coord=make('TexCoord').outputs
    local=coord['Object']
    seed=attr('grain_offset')
    v=plus(local,seed)
    block,pressed,bottom=split(attr('surface'))
    info=make('ObjectInfo').outputs
    age=info['Alpha']
    tint=info['Color']
    x,y,z=split(local)
    gx,gy,gz=[ab(sub(mul(u,2),1)) for u in split(coord['Generated'])]
    # Combine large-scale bleaching with capillary staining, grit and drag marks.
    clouds=noise(v,(6,9,8),4,'Weathering')
    stain=noise(v,(32,36,29),4,'Ground in dirt')
    drip=noise(v,(105,110,6),3,'Water streaks')
    grit=noise(v,(680,680,680),2,'Pores')
    edge=mx(mx(fade(gx,.76,1),fade(gy,.67,1)),mul(block,fade(gz,.46,1)))
    dirt=mul(age,add(mul(edge,add(.18,mul(.89,stain))),
                       mul(.77,fade(clouds,.50,.79)),mul(.42,fade(drip,.54,.8)),
                       mul(.55,fade(stain,.55,.78))))
    # Offset radial grain around knots; fixed local axes follow each board.
    knot=make('TexVoronoi',[prod(v,(3.8,6.7,1.1))],'Knot centres')
    knot.inputs['Scale'].default_value=1
    dist=add(knot.outputs['Distance'],mul(.043,stain))
    core=fade(dist,.115,.052)
    halo=mul(fade(dist,.21,.10),mathop('SINE',mul(dist,164)))
    drift=noise(v,(6,23,24),3,'Fibre curl')
    bend=add(mul(.008,drift),mul(.009,fade(dist,.21,.08)))
    yz=prod(plus(plus(local,prod(seed,(0,.026,-.022))),prod(bend,(0,1,.72))),(0,1,1.1))
    rad=make('VectorMath',[yz],operation='LENGTH').outputs['Value']
    ring=mathop('SINE',add(mul(1540,rad),mul(4,stain)))
    fib=noise(plus(v,prod(bend,(0,.32,.18))),(12,850,930),3,'Torn fibres')
    strand=noise(v,(5,103,112),4,'Long fibres')
    saw=mathop('SINE',add(mul(1770,z),mul(146,x),mul(87,y),mul(5,clouds)))
    raw=add(mul(.93,sub(fib,.5)),mul(1.04,sub(strand,.5)),mul(.163,ring),
            mul(-.65,core),mul(.11,halo),mul(mul(.085,saw),mx(block,gx)))
    flakes=make('TexVoronoi',[prod(v,(208,176,365))],'Pressed chips',feature='F1')
    flakes.inputs['Scale'].default_value=1
    chip=add(mul(1.32,sub(flakes.outputs['Color'],.5)),mul(.88,sub(grit,.5)),
             mul(.39,sub(flakes.outputs['Distance'],.5)))
    texture=add(mul(sub(1,pressed),raw),mul(pressed,chip),mul(.86,sub(grit,.5)),
                mul(.68,sub(stain,.5)))
    track=ab(sub(ab(x),.293))
    rubber=mul(bottom,mul(fade(add(track,mul(.026,stain)),.077,.051),
                          add(.22,mul(.46,fade(fib,.41,.64)))))
    factor=mx(.055,mul(sub(1,rubber),mul(mx(.14,sub(1,dirt)),add(1.08,texture))))
    bleach=mul(age,mul(.7,fade(clouds,.29,.61)))
    worn=mix(tint,prod(tint,(.78,.94,1.19)),bleach)
    # Object-local switches keep material sharing cheap across many pallets.
    wet=make('Attribute',attribute_type='OBJECT',attribute_name='v3_wet').outputs['Fac']
    soil=make('Attribute',attribute_type='OBJECT',attribute_name='v3_mud').outputs['Fac']
    end=fade(gx,.78,.997)
    absorb=mul(wet,add(.16,mul(.72,end)))
    base=prod(worn,mul(factor,sub(1,absorb)))
    # Lower third of blocks, plus splashes and streaks across the runners.
    z01=split(coord['Generated'])[2]
    band=add(mul(block,fade(z01,.34,.055)),mul(bottom,sub(1,mul(.53,z01))))
    specks=add(mul(.48,stain),mul(.37,grit),mul(.55,clouds))
    cover=mul(soil,mul(mx(bottom,mul(block,fade(z01,.345,.32))),
                       fade(add(mul(.37,band),specks),.862,.976)))
    loam=prod(rgb('81512c')[:3],mx(.21,add(mul(.76,stain),mul(.62,grit),-.22)))
    plug(p.inputs['Base Color'],mix(base,loam,cover))
    plug(p.inputs['Roughness'],add(.94,mul(-.52,wet),mul(.18,mul(wet,cover))))
    height=add(texture,mul(-.39,dirt),mul(-.15,rubber),mul(.8,cover))
    bump=make('Bump',label='Rough sawn surface')
    bump.location=(factor.node.location.x+250,-820)
    bump.inputs['Strength'].default_value=.63
    bump.inputs['Distance'].default_value=.00068
    plug(bump.inputs['Height'],height)
    plug(p.inputs['Normal'],bump.outputs[0])
    p.location=(max(n.location.x for n in t.nodes)+280,0)
    t.nodes.get('Material Output').location=(p.location.x+350,0)
    m['built']=True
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

def brand(block,side,col,m):
    # Vector stamp in block-local XZ. Flip horizontal axis on the far face.
    v,f=[],[]
    def poly(coords):
        f.append(tuple(range(len(v),len(v)+len(coords))))
        v.extend((-side*x*.91,side*(block["size_mm"][1]/2+.14),z*.86) for x,z in coords)
    for i in range(96):
        if (i*41+block["block_id"]*3)%71<6: continue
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

def loft(rings):
    """Closed polygonal sections, right handed along the extrusion axis."""
    n=len(rings[0])
    v=[pt for ring in rings for pt in ring]
    f=[tuple(reversed(range(n))),tuple(range(len(v)-n,len(v)))]
    for i in range(len(rings)-1):
        for j in range(n):
            a=i*n+j
            b=i*n+(j+1)%n
            f.append((a,b,b+n,a+n))
    return v,f

def block_mesh(name,size,r,wear,pressed,parent,col,mats):
    a,b,c=[q/2 for q in size]
    # Irregular chamfers and splits that wander as they descend from the top.
    corners=[(-a,-b),(a,-b),(a,b),(-a,b)]
    cuts=[r.uniform(2,9)*(1.25 if pressed else 1)*wear for _ in corners]
    cuts[r.randrange(4)]+=r.uniform(8,16)
    lean=r.uniform(-3.6,3.6) if r.random()<.65 else 0
    cracks=[r.uniform(.32,.68) for _ in corners]
    starts=[r.uniform(.02,.73) for _ in corners]
    rings=[]

    for t in [0,.045,.17,.32,.5,.63,.81,.95,1]:
        ring=[]
        rim=1.9 if t in (0,1) else 0
        corner=[min(min(a,b)*.46,rim+cut*r.uniform(.64,1.45)+r.uniform(.4,4)*abs(2*t-1)**4) for cut in cuts]
        for k,(x,y) in enumerate(corners):
            u,w=corners[(k+1)%4]
            length=math.hypot(u-x,w-y)
            dx,dy=(u-x)/length,(w-y)/length
            def at(s,d):
                ring.append((x+dx*s-dy*d,y+dy*s+dx*d,(2*t-1)*c))
            at(corner[k],rim)
            q=length*cracks[k]+r.uniform(-1.75,1.75)
            depth=max(0,(t-starts[k])/(1-starts[k]))*wear
            width=.14+depth*r.uniform(.6,2.4)
            at(q-width,rim)

            at(q,rim+depth*r.uniform(4,14))
            at(q+width,rim)
            at(length-corner[(k+1)%4],rim)
            for frac in (.29,.66):
                chip=r.uniform(.54,1.24) if pressed else r.uniform(.48,.96)
                inset=(corner[(k+1)%4]-rim)*chip
                ring.append((u-dx*(rim+inset*(1-frac))-dy*(rim+inset*frac),
                             w-dy*(rim+inset*(1-frac))+dx*(rim+inset*frac),(2*t-1)*c))
        rings.append([(x+lean*(t-.5),y,z) for x,y,z in ring])
    v,f=loft(rings)
    o=mesh(name,v,f,parent,col,mats[0])
    o.data.materials.append(mats[1])
    n=len(rings[0])
    for h in range(len(rings)-1):
        for k in range(4):
            if (h+1)/8>starts[k]+.12 and (not pressed or r.random()<.38):
                for j in (1,2): o.data.polygons[2+h*n+7*k+j].material_index=1
    return o

def bow(x,L,amount):
    return amount*sin(2*pi*x/L)**2

def break_deck(rings,r):
    # Break just beyond the centre bearer. The outer end stays on its support.
    # Paired cut profiles share their jagged path across the width.
    cut=r.uniform(133,161)
    drop=r.uniform(43,63)
    teeth=[r.uniform(-18,18) for i in range(11)]
    teeth[3]=28
    teeth[7]=-28
    ring=min(rings,key=lambda row:abs(row[0][0]-cut))
    def fracture(gap,sag):
        return [(cut+teeth[min(j,21-j)]+gap,y,z-sag)
                for j,(_,y,z) in enumerate(ring)]
    left=[row for row in rings if row[0][0]<cut-45]
    right=[row for row in rings if row[0][0]>cut+45]
    for i,row in enumerate(right):
        right[i]=[(x,y,z-drop*max(0,min(1,(422-x)/(422-cut)))) for x,y,z in row]
    return left+[fracture(-7,0)], [fracture(7,drop)]+right

def board_mesh(name,size,r,wear,amount,chip,crack,parent,col,mats,low=False,broken=None):
    L,W,H=size
    a,b,c=L/2,W/2,H/2
    endchips=[r.uniform(1,12)*wear for _ in range(4)]
    if chip: endchips[1]=r.uniform(53,76)
    split=[r.uniform(-b*.235,b*.235) for _ in range(2)]
    depths=[r.uniform(10,52)*wear,r.uniform(9,44)*wear]
    if crack: depths[1]=min(185,L*.19)
    # End checks cut through the thickness. Closely spaced stations round the lips.
    axes=[-a,-a+4,-a+12]+[a*i/13 for i in range(-12,13)]+[a-12,a-4,a]
    rings=[]
    for x in axes:
        side=int(x>0)
        t=min(1,(a-abs(x))/13)
        z=bow(x,L,amount)
        edge=[r.uniform(.1,1.45)*wear for _ in range(2)]
        if r.random()<.28 and t==1: edge[r.randrange(2)]+=r.uniform(2,6)*wear
        bevel=min(c*.39,r.uniform(1.35,3.65)*wear)
        ring=[]
        def pt(y,h,offset=0):
            ring.append((x+offset*(1 if x<0 else -1),y,z+h))
        gap=(2.6 if crack and side else .95)*wear

        # Use one split path on each half, blending across the middle.
        at=split[side] if abs(x)>a*.47 else (split[0]*(.5-x/L)+split[1]*(.5+x/L))

        for sign in (-1,1):
            for j in range(2):
                k=j if sign==-1 else 1-j
                s=2*k-1
                yy=b-edge[k]
                corner=endchips[2*side+k]
                loss=corner*(1-t)
                if chip and not side and k==1: yy-=min(.31*b,corner*.35)*max(0,1-(x+a)/90)
                profile=[(yy,c-bevel,loss*.64),(yy-bevel*.28,c-bevel*.31,loss*.46),
                         (yy-bevel,c,loss*.29),(yy-bevel-4,c,loss*.15)]
                if j==1: profile.reverse()
                for y,h,off in profile: pt(y*s,h*sign,off)
                if j==0:
                    for m in (-1,0,1):
                        # The stations converge at the root, avoiding crossed quads.
                        pt(at-sign*m*gap,sign*c)
        rings.append(ring)
    # Extend a narrow cut only into the end cap. Keep interior cross-sections
    # behind the tip, so the top and bottom faces never fold back on themselves.
    for side,sgn in ((0,-1),(1,1)):
        steps=0
        limit=max(depths[side],endchips[2*side]*.65,endchips[2*side+1]*.65)
        for j in range(len(rings)//2):
            if a-abs(axes[-1-j if side else j])>limit+10: break
            steps+=1
        outer=rings[-1 if side else 0]
        for k in (5,16):
            _,y,h=outer[k]
            outer[k]=(sgn*(a-depths[side]),y,h)
        if steps>1:
            if side: del rings[-steps:-1]
            else: del rings[1:steps]
    if low:
        # Keep end lips, supports and the two peaks of the bow.
        rings=[row for i,row in enumerate(rings) if i in (0,1,len(rings)-2,len(rings)-1)
               or i%3==0 or abs(row[0][0])<1]
    pieces=break_deck(rings,broken) if broken else [rings]
    v,f,dark=[],[],[]
    for piece in pieces:
        verts,faces=loft(piece)
        offset=len(v)
        v.extend(verts)
        if offset: f.extend(tuple(i+offset for i in face) for face in faces[2:])
        else: f.extend(faces[2:])
        for side,base in [(0,offset),(1,len(v)-len(piece[0]))]:
            for k in range(10):
                if k in (4,5): dark.append(len(f))
                face=[base+k,base+k+1,base+20-k,base+21-k]
                if not side: face.reverse()
                f.append(tuple(face))
    o=mesh(name,v,f,parent,col,mats[0])
    o.data.materials.append(mats[1])
    for i in dark: o.data.polygons[i].material_index=1
    o['bow_mm']=amount
    return o

def nails(board,centers,col,m,r):
    L,W,H=board['size_mm']
    v,f=[],[]
    for center in centers:
        for k in (-1,1):
            x=center+19*k+r.uniform(-4,4)
            y=k*(W/2-17)+r.uniform(-3,3)
            rad=r.uniform(3.5,4.7)
            z=H/2+bow(x,L,board['bow_mm'])
            solid(v,f,[(x+rad*cos(i*pi/7),y+rad*sin(i*pi/7)) for i in range(14)],z-1.2,z+.37)
    mesh('fasteners_'+board.name,v,f,board,col,m,.13).pass_index=board.pass_index

def mark(o,side,col,m,r):
    """Hand-painted inventory number, sometimes on a torn label."""
    L,W,H=o['size_mm']
    y=side*(W/2+.36)
    v,f=[],[]
    def poly(points):
        f.append(tuple(range(len(v),len(v)+len(points))))
        v.extend([(-side*(x+.09*z),y,z) for x,z in points])
    label=r.random()<.46
    if label:
        poly([(-26,-14),(-11,-16),(-5,-12),(2,-15),(24,-14),(23,16),(-25,15)])
        y+=side*.11
    for offset in (-10,10):
        segments=[(0,10,13,10),(13,10,13,0),(13,0,13,-10),(13,-10,0,-10),
                  (0,-10,0,0),(0,0,0,10),(0,0,13,0)]
        for i in r.choice(['012345','12','01643','01623','5612','05623','056234','012','0123456','015623']):
            x,z,a,b=segments[int(i)]
            lo=offset-6.5
            poly([(lo+min(x,a)-1,min(z,b)-1),(lo+max(x,a)+1,min(z,b)-1),
                  (lo+max(x,a)+1,max(z,b)+1),(lo+min(x,a)-1,max(z,b)+1)])
    tag=mesh('inventory_'+o.name,v,f,o,col,m)
    tag.pass_index=o.pass_index
    if label:
        tag.data.materials.append(mat('Paper','b8a989')[0])
        tag.data.polygons[0].material_index=1

def wrap(o,side,col,r):
    """A single torn flap caught between the bearer and a perimeter block."""
    L,W,H=o['size_mm']
    film,p=mat('Stretch wrap','dde0d9',.28)
    p.inputs['Alpha'].default_value=.34
    p.inputs['Specular IOR Level'].default_value=.51
    v,f=[],[]
    flip=r.choice([-1,1])
    left=r.uniform(-.32,-.21)*L
    for i in range(13):
        u=i/12
        drop=r.uniform(.39,.73)*H*(1-.47*u)
        for j in range(5):
            t=j/4
            x=left+u*L*.53+flip*9*t
            y=W/2+.45+t*(5+sin(27*u+t*2)*3.2+3.8*t)
            v.append((-side*x,side*y,H/2+1-drop*t))
            k=len(v)-1
            if i and j: f.append((k-6,k-5,k,k-1))
    mesh('wrap_'+o.name,v,f,o,col,film).pass_index=o.pass_index

def patches(o,col,m,r,kind,side=1,high=False):
    L,W,H=o['size_mm']
    v,f=[],[]
    snow=kind=='snow'
    paint=kind=='paint'
    count=r.randint(2,5) if snow else 13 if paint else 29
    if not high and not snow: count=8 if paint else 16
    for j in range(count):
        if paint:
            x,y=r.uniform(-L*.26,L*.26),r.uniform(-13,13)
            a=r.uniform(9,17) if j<2 else r.uniform(.8,4)
            b=a*r.uniform(.33,.92)
        elif snow:
            x,y=r.uniform(-.35,.35)*L,r.uniform(-.25,.25)*W
            a,b=r.uniform(45,180),W*r.uniform(.24,.48)
        else:
            x,y=r.uniform(-.44,.44)*L,r.uniform(-.29,.29)*W
            a=r.uniform(5,52)
            b=min(W*.175,a*r.uniform(.27,.8))
        h=r.uniform(9,34) if snow else r.uniform(.18,.41) if paint else r.uniform(.7,3.1)
        def point(u,w,t):
            if paint: return (-side*u,side*(W/2+t+.25),w)
            return (u,side*w,side*(H/2+t)+bow(u,L,o['bow_mm']))
        start=len(v)
        v.append(point(x,y,h))
        n=(38 if high else 15) if snow else (11 if high else 8)
        steps=(7 if high else 3) if snow else 2
        radii=[r.uniform(.66,1.18) for _ in range(n)]
        for k in range(1,steps+1):
            for i in range(n):
                theta=2*pi*i/n
                dist=k/steps*radii[i]
                z=h*(1-(k/steps)**2)**.55*r.uniform(.76,1.11) if k<steps else -.58
                v.append(point(x+a*cos(theta)*dist,y+b*sin(theta)*dist,z))
            for i in range(n):
                u=start+1+(k-1)*n+i
                w=start+1+(k-1)*n+(i+1)%n
                f.append((start,u,w) if k==1 else (u-n,u,w,w-n))
        f.append(tuple(reversed(range(len(v)-n,len(v)))))
    obj=mesh(kind+'_'+o.name,v,f,o,col,m)
    obj.pass_index=o.pass_index
    if snow:
        obj.data.polygons.foreach_set('use_smooth',[True]*len(obj.data.polygons))
        ice=mat('Glaze ice','a4bdc9',.27)[0]
        rings=[]
        for i in range(18):
            u=x+a*(i/9-1)
            z=H/2+bow(u,L,o['bow_mm'])
            d=r.uniform(4,14)*sin(pi*i/17)+1
            rings.append([(u,(1 if y>0 else -1)*W/2+cos(t*pi/4)*d*.42,
                           z-3+sin(t*pi/4)*d*.71) for t in range(8)])
        v,f=loft(rings)
        mesh('ice_'+o.name,v,f,o,col,ice).pass_index=o.pass_index

def set_layers(**states):
    for name,enabled in states.items():
        if name not in LAYERS: raise ValueError(name)
        c=bpy.data.collections[COL].children['EUR | '+name]
        c.hide_render=c.hide_viewport=not enabled
        if name=='mud':
            for ob in bpy.data.collections[COL].children['EUR | Timber'].objects:
                if 'size_mm' in ob: ob['v3_mud']=float(bool(enabled))
            bpy.data.collections[COL].objects[0]['mud']=bool(enabled)
    bpy.context.view_layer.update()

def set_variant(material_variant):
    if material_variant not in VARIANTS: raise ValueError(VARIANTS)
    col=bpy.data.collections[COL]
    wide=col.objects[0]['pallet_type']=='generic_1000'
    for o in col.all_objects:
        if 'mixed_wood' in o:
            key=o['mixed_wood'] if material_variant=='mixed' else material_variant
            if key=='two_tone': key='fresh' if o['repaired'] else 'gray'
            o['v3_wet']=float(key=='wet')
            yellow=o.get('pressed',False) and material_variant in ('mixed','fresh','brown')
            color=rgb('ffe595' if yellow else PALETTE[key])
            age=o['wear']
            if key=='fresh' and (wide or material_variant=='two_tone'): age*=.4
            o.color=(*(color[i]*o['tint'][i] for i in range(3)),age)
    col.objects[0]['variant']=material_variant
    bpy.context.view_layer.update()

def clear_asset():
    old=bpy.data.collections.get(COL)
    if not old: return
    if not old.get('eur_generated'): raise ValueError('Collection name in use')
    objs=list(old.all_objects)
    data=[o.data for o in objs if o.data and o.data.users==1]
    bpy.data.batch_remove(ids=[*objs,*data,*old.children,old])

def layout(seed,pallet_type):
    r=random.Random(str(seed)+'/stock')
    g=pallet_type!='epal'
    W=r.choice([800,1000]) if g else 800
    n=r.randint(4,7) if g else 5
    if pallet_type=='generic_1000':
        W=1000
        n=r.choice([6,7,7,7,7,7,7,7])
    if g:
        top=r.randint(15,22)
        base=r.randint(15,20)
        cross=r.randint(15,22)
        height=r.randint(max(120,70+top+base+cross),min(150,100+top+base+cross))
        limit=min(145,(W-18*(n-1))//n)
        widths=[r.randint(70,limit) for i in range(n)]
        if r.random()<.28: widths=[widths[0]]*n
        bottoms=[r.randint(76,114) for i in range(3)]
        spans=[r.randint(97,145) for i in range(3)]
    else:
        top=r.randint(19,24)
        base=r.randint(19,24)
        cross=r.randint(20,24)
        height=144
        widths=[w+r.choice([-5,-4,-3,-2,2,3,4,5]) for w in [145,100,145,100,145]]
        bottoms=[w+r.randint(-4,4) for w in (100,145,100)]
        spans=[145+r.randint(-4,4) for i in range(3)]
    gaps=[r.uniform(.65,1.6) if g else r.uniform(.94,1.06) for i in range(n-1)]
    extra=W-sum(widths)-12*(n-1)
    pos=-W/2
    deck=[]
    for i,w in enumerate(widths):
        deck.append((pos+w/2,w))
        if i<n-1: pos+=w+12+extra*gaps[i]/sum(gaps)
    return W,height,top,base,cross,deck,bottoms,spans

def build_pallet(material_variant='mixed',defects=None,seed=42,pallet_type='epal',detail='low',pressed_ratio=None):
    if material_variant not in VARIANTS: raise ValueError(VARIANTS)
    if pallet_type not in ('epal','generic','generic_1000') or detail not in ('low','high'):
        raise ValueError('Expected epal/generic/generic_1000 and low/high')
    W,height,top,base,cross,deck,bottoms,spans=layout(seed,pallet_type)
    n=len(deck)
    if pressed_ratio is not None and not 0<=pressed_ratio<=1:
        raise ValueError('pressed_ratio must be in [0,1]')
    g=pallet_type!='epal'
    high=detail=='high'
    def rng(tag): return random.Random(str(seed)+'/'+tag)
    d=dict(defects or {})
    keys=('missing_board','missing_block','chip','crack','skew','broken_board','rotated_block')
    if set(d)-set(keys): raise ValueError(keys)
    for key in keys:
        ids=list(range(1,10 if key in ('missing_block','skew','rotated_block') else n+1))
        if key in ('chip','crack','skew','broken_board','rotated_block'):
            missing=d['missing_block' if key in ('skew','rotated_block') else 'missing_board']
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
    root['pallet_type']=pallet_type
    root['size_mm']=[1200,W,height]
    root['detail']=detail
    root['deck_count']=n
    root['version']=3
    parts=collection('EUR | Timber',col)
    steel=collection('EUR | Nails',col)
    layers={k:collection('EUR | '+k,col) for k in LAYERS}
    mats=(wood(),mat('Checks','291c12')[0])
    iron,p=mat('Oxidized steel','574335',.76)
    p.inputs['Metallic'].default_value=.46
    ink,p=mat('Burn mark','271912')
    if not ink.get('worn'):
        t=ink.node_tree
        tex=t.nodes.new('ShaderNodeTexNoise')
        tex.location=(-490,100)
        tex.inputs['Scale'].default_value=26
        tex.inputs['Detail'].default_value=4
        fade=t.nodes.new('ShaderNodeMapRange')
        fade.location=(-220,100)
        fade.inputs[1].default_value=.39
        fade.inputs[2].default_value=.62
        fade.inputs[3].default_value=.98
        fade.inputs[4].default_value=.04
        t.links.new(tex.outputs[0],fade.inputs[0])
        t.links.new(fade.outputs[0],p.inputs['Alpha'])
        ink['worn']=True
    snow=mat('Snow','e7eff5',.92)[0]
    mud=mat('Soil','493424',.97)[0]
    paints=[mat(k,c)[0] for k,c in zip(('red','green','blue'),('922f21','335e42','304e76'))]
    age=rng('weather').uniform(.54,.94)
    root['wear']=age
    brightness=rng('value').uniform(.79,1.13)
    replaced=rng('repair').sample([i for i in range(1,n+1) if i!=d['missing_board']],1)
    def sample_ids(label,ids):
        return set(rng(label).sample(ids,max(1,len(ids)//3)))
    available=[i for i in range(1,10) if i!=d['missing_block']]
    repairs=sample_ids('fresh boards',[i for i in range(1,n+1) if i!=d['missing_board']])
    repairs.update(8+i for i in sample_ids('fresh blocks',available))
    repairs.add(rng('fresh runner').choice([18,19,20]))
    def part(name,idx,size,pos,angle=0,block=False,pressed=False,chip=False,crack=False):
        r=rng(name)
        wear=min(.99,age*r.uniform(.81,1.23)+.08*block)
        if block:
            o=block_mesh(name,size,r,wear*(1.19 if g else 1),pressed,root,parts,mats)
        else:
            amount=r.uniform(-1.7,1.7) if g else r.uniform(-1.1,1.1)
            if name.startswith('bottom'): amount=abs(amount)
            if pallet_type=='generic_1000' and name.startswith('deck'): amount=-abs(amount)
            broken=idx==d['broken_board'] and name.startswith('deck')
            o=board_mesh(name,size,r,wear,amount,chip,crack,root,parts,mats,
                         not high,rng('break') if broken else None)
            if broken: o['broken']=True
        o.location=Vector(pos)*.001
        o.rotation_euler.z=angle
        o['size_mm']=list(map(float,size))
        o['surface']=[float(block),float(pressed),float(name.startswith('bottom'))]
        o['grain_offset']=[r.uniform(-1,1) for _ in range(3)]
        for field in ('surface','grain_offset'):
            layer=o.data.attributes.new(field,'FLOAT_VECTOR','POINT')
            layer.data.foreach_set('vector',list(o[field])*len(o.data.vertices))
        o['wear']=wear
        o['repaired']=idx in repairs
        value=brightness*r.uniform(.74,1.2)*(.86 if block else 1)
        o['tint']=[value*r.uniform(.91,1.09) for _ in range(3)]
        o.pass_index=idx
        o['mixed_wood']='fresh' if idx in replaced else rng(name+'age').choice(['brown','gray','brown','gray','brown','gray','black'])
        return o
    xs=(-600+spans[0]/2,0,600-spans[2]/2)
    def fit(name):
        r=rng(name+'fit')
        return (r.choice([-1,1])*r.uniform(5,20),r.uniform(-.006,.006)) if g else (0,r.uniform(-.002,.002))
    snow_ids=rng('drifts').sample([i for i in range(1,n+1) if i!=d['missing_board']],max(2,n-2))
    if d['broken_board'] in snow_ids:
        others=[idx for idx in range(1,n+1) if idx not in snow_ids and idx!=d['missing_board']]
        if others: snow_ids.append(others[0])
    for i,(y,w) in enumerate(deck,1):
        if i==d['missing_board']: continue
        name='deck_board_'+str(i)
        shift,rot=fit(name)
        o=part(name,i,(1200,w,top),(shift,y,height-top/2),rot,chip=i==d['chip'],crack=i==d['crack'])
        if high: nails(o,[x-shift for x in xs],steel,iron,rng(name+'n'))
        if i in snow_ids and i!=d['broken_board']: patches(o,layers['snow'],snow,rng(name+'s'),'snow',high=high)
    if pallet_type=='generic_1000' and high:
        # Include the actual protrusion of the fasteners in stacking height.
        peak=max(1000*(ob.parent.location.z+max(v.co.z for v in ob.data.vertices))
                 for ob in steel.objects)
        root['size_mm']=[1200.,float(W),round(max(height,peak),4)]
    for i,x in enumerate(xs,1):
        name='cross_board_'+str(i)
        shift,rot=fit(name)
        part(name,20+i if n>5 else 5+i,(W,spans[i-1],cross),(x,shift,height-top-cross/2),pi/2+rot)
    names=['corner_1','mid_1','corner_2','mid_2','center','mid_3','corner_3','mid_4','corner_4']
    bh=height-base-cross-top
    chips=rng('chips').sample(range(1,10),rng('mix').randint(3,6) if g else 2)
    if pressed_ratio is not None:
        chips=rng('chips').sample(available,int(len(available)*pressed_ratio+.5))
    root['pressed_count']=len(set(chips).intersection(available))
    for j,w in enumerate(bottoms):
        y=(j-1)*(W-w)/2
        name='bottom_board_'+str(j+1)
        shift,rot=fit(name)
        plank=part(name,18+j,(1200,w,base),(shift,y,base/2),rot)
        patches(plank,layers['dirt'],mud,rng(name),'dirt',-1,high)
        for k,x in enumerate(xs):
            i=3*j+k+1
            if i==d['missing_block']: continue
            r=rng('block'+str(i))
            sx,sy=(r.randint(75,145),r.randint(75,145)) if g else (145,145 if j==1 else 100)
            dx,dy=(r.uniform(-9,9),r.uniform(-9,9)) if g else (0,0)
            bx=(k-1)*(1200-sx)/2+dx
            by=(j-1)*(W-sy)/2+dy
            rot=r.uniform(-.055,.055) if g else r.uniform(-.009,.009)
            if i==d['skew']: rot=math.radians(rng('angle').choice([-14,12]))
            if i==d['rotated_block']:
                turn=rng('rotated_block_angle')
                rot=math.radians(turn.choice([-1,1])*turn.uniform(10,25))
            o=part('block_'+names[i-1],8+i,(sx,sy,bh),(bx,by,base+bh/2),rot,True,i in chips)
            o['block_id']=i
            o['pressed']=i in chips
            if j!=1:
                side=j-1
                if not g and k!=1: brand(o,side,layers['epal'],ink)
                if g:
                    if r.random()<.42: mark(o,side,parts,ink,r)
                    plastic=rng(str(i)+'wrap')
                    if plastic.random()<.12: wrap(o,side,parts,plastic)
                patches(o,layers['paint'],paints[k],rng(o.name+'p'),'paint',side,high)
    set_variant(material_variant)
    set_layers(epal=not g,paint=False,snow=False,dirt=False,mud=False)
    return root

def main():
    if not bpy.app.background:
        build_pallet()
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pallet-type',choices=('epal','generic','generic_1000'),default='epal')
    parser.add_argument('--pressed-ratio',type=float,default=None)
    parser.add_argument('--detail',choices=('low','high'),default='low')
    parser.add_argument('--variant',default='mixed',choices=VARIANTS)
    parser.add_argument('--defects',type=json.loads,default={})
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--layers',nargs='*',choices=LAYERS,default=['epal'])
    parser.add_argument('--out',default='pallet.blend')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    src=os.path.abspath(__file__)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root=build_pallet(args.variant,args.defects,args.seed,args.pallet_type,args.detail,args.pressed_ratio)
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
                s.shading.color_type="OBJECT"
                s.shading.show_cavity=True
                s.shading.cavity_type='BOTH'
            elif area.type=='TEXT_EDITOR': area.spaces.active.text=doc
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out),compress=True)

if __name__=='__main__': main()
