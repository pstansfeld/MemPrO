#Version 6 of MemBrain (WIP)

import os
import warnings
import jax.numpy as jnp
from jax import config
import jax
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize as scipy_minimize
import time
from enum import Enum
from functools import partial, lru_cache
import datetime
from jax import tree_util
import shutil
import re
import shlex
import sys
from collections import defaultdict
try:
	from mempro import structure_io, uniprot_side, two_membranes
except ImportError:
	#Run as a script from a clone
	sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
	import structure_io, uniprot_side, two_membranes

PATH_TO_INSANE = os.environ.get("PATH_TO_INSANE", "")

warnings.filterwarnings('ignore')

#We define some enumerations for use later

Reses = {"ALA":0,"GLY":1,"ILE":2,"LEU":3,"PRO":4,"VAL":5,"PHE":6,"TYR":7,"TRP":8,"ARG":9,"LYS":10,"HIS":11,"SER":12,"THR":13,"ASP":14,"GLU":15,"ASN":16,"GLN":17,"CYS":18,"MET":19,"UNK":20}

Beads = {"BB":0,"SC1":1,"SC2":2,"SC3":3,"SC4":4,"SC5":5,"SC6":6}

Beadtype = {"SP2":0, #p4
	"TC3" : 1, #p4
	"SP1" : 2, #P1
	"P2" : 3, #p5
	"SC2" :4, #AC2
	"SP2a" : 5, #p5
	"SC3" :6, #c3
	"SC4": 7, #SC5
	"TC5" : 8, #SC5
	"TC4" : 9, #SC4
	"TN6" : 10, #SP1
	"TN6d" : 11, #SNd
	"SQ3p" : 12, #Qp
	"SQ4p" : 13, #Qp
	"TN5a" : 14, #SP1
	"TP1" :15, #P1
	"SQ5n" : 16, #Qa
	"Q5n" : 17, #Qa
	"TC6" : 18, #c5
	"C6" : 19, #c5
	"P5" : 20, #p5
	"SP5" : 21, #p4
	"GHOST" : 22} #May need for PG as well}

ResToBead = [["SP2","TC3"],["SP1"],["P2","SC2"],["P2","SC2"],["SP2a","SC3"],["SP2","SC3"],["P2","SC4","TC5","TC5"],["P2","TC4","TC5","TC5","TN6"],["P2","TC4","TN6d","TC5","TC5","TC5"],["P2","SC3","SQ3p"],["P2","SC3","SQ4p"],["P2","TC4","TN6d","TN5a"],["P2","TP1"],["P2","SP1"],["P2","SQ5n"],["P2","Q5n"],["P2","P5"],["P2","SP5"],["P2","TC6"],["P2","C6"],["GHOST"]]
AtomsToBead = [[["N","C","O"],["CB"]],[["N","C","O","CA"]],[["N","C","O"],["CB","CD1","CG1","CG2"]],[["N","C","O"],["CB","CG","CD1","CD2"]],
				 [["C","O"],["CB","CA","CD","CG","N"]],[["N","C","O"],["CB","CG1","CG2"]],[["N","C","O"],["CB","CA","CG"],["CD1","CE1"],["CD2","CE2"]],
				 [["N","C","O"],["CB"],["CD1"],["CD2"],["CZ"]],[["N","C","O"],["CB"],["CG","NE1","CD1"],["CD2","CE2"],["CZ3","CE3"],["CZ2","CH2"]],
				 [["N","C","O"],["CB","CG","CD"],["NE","CZ","NH2","NH1"]],[["N","C","O"],["CB","CG"],["CD","CE","NZ"]],[["N","C","O"],["CB","CG"],["CD2","NE2"],["ND1","CE1"]],
				 [["N","C","O"],["CB","OG"]],[["N","C","O"],["CB","CG2","OG1"]],[["N","C","O"],["CB","CG","OD2"]],[["N","C","O"],["CD","CG","OE2","OE1"]],
				 [["N","C","O"],["CB","CG","ND2"]],[["N","C","O"],["CD","CG","NE2"]],[["N","C","O"],["SG","CB"]],[["N","C","O"],["SD","CE","CG"]],[]]	
		
	
#Device settings have to be known before JAX starts, so -nc and -dev are read here (they override NUM_CPU / MEMPRO_DEVICE)
def _pre_parse_device_args():
	import argparse
	pre = argparse.ArgumentParser(add_help=False)
	pre.add_argument("-nc","--num_cpus",type=int,default=None)
	pre.add_argument("-dev","--device",default=None)
	pre.add_argument("-sp","--single_precision",action="store_true")
	pre_args,_ = pre.parse_known_args()
	if pre_args.num_cpus is not None:
		os.environ["NUM_CPU"] = str(pre_args.num_cpus)
	if pre_args.device is not None:
		os.environ["MEMPRO_DEVICE"] = pre_args.device
	if pre_args.single_precision:
		os.environ["MEMPRO_SINGLE_PRECISION"] = "1"
_pre_parse_device_args()

#We need to force JAX to fully utilize a multi-core cpu
#By default one device per performance core: each batch of minimisations waits for its slowest device, so on CPUs with
#efficiency cores (e.g. Apple Silicon, 4P+6E on an M4) using every core is slower (4G1U: 24 s on 10 cores, 16 s on 4)
def default_device_count():
	try:
		import subprocess
		perf_cores = subprocess.run(["sysctl","-n","hw.perflevel0.physicalcpu"],capture_output=True,text=True,timeout=5)
		if perf_cores.returncode == 0 and perf_cores.stdout.strip().isdigit():
			return int(perf_cores.stdout.strip())
	except (OSError,subprocess.SubprocessError):
		pass
	return os.cpu_count()
no_cpu = int(os.environ.get("NUM_CPU", default_device_count()))
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")+" --xla_force_host_platform_device_count="+str(no_cpu)).strip()
jax_version = tuple(int(v) for v in jax.__version__.split(".")[:3] if v.isdigit())
#The legacy (non-thunk) CPU runtime is faster for MemPrO's scan/cond-heavy loops but only exists up to JAX 0.6.0
if jax_version <= (0,6,0):
	os.environ["XLA_FLAGS"] += " --xla_cpu_use_thunk_runtime=false"
#XLA's YNNPACK CPU fusions (JAX >= 0.9) intermittently overflow a worker thread's stack on the large vectorised
#potentials in MemPrO/MemPrOD (SIGBUS in slinky::eval_non_inlined); turning them off costs no measurable speed
if jax_version >= (0,9,0) and "xla_cpu_experimental_ynn_fusion_type" not in os.environ["XLA_FLAGS"]:
	os.environ["XLA_FLAGS"] += " --xla_cpu_experimental_ynn_fusion_type="


#This is useful for debugging nans in grad
#config.update("jax_debug_nans",True)

#forcing JAX to use x64 floats rather than x32, unless -sp asks for single precision (much faster on consumer GPUs)
single_precision = os.environ.get("MEMPRO_SINGLE_PRECISION","0") not in ["","0"]
config.update("jax_enable_x64",not single_precision)
if single_precision:
	#Explicit float64 requests in the code fall back to float32 with a warning for each one
	warnings.filterwarnings("ignore",message="Explicitly requested dtype")
#Scales dot products away from exactly -1 so z-alignment quaternions never have zero norm (1-1e-8 rounds to 1 in float32)
rot_ep = 1-1e-6 if single_precision else 1-1e-8

#Keep compiled XLA programs between runs (they take ~15 s to build each time); JAX_COMPILATION_CACHE_DIR overrides
#the location and MEMPRO_NO_JAX_CACHE=1 turns this off
if os.environ.get("MEMPRO_NO_JAX_CACHE","0") in ["","0"] and "JAX_COMPILATION_CACHE_DIR" not in os.environ:
	config.update("jax_compilation_cache_dir",os.path.join(os.environ.get("XDG_CACHE_HOME",os.path.expanduser("~/.cache")),"mempro","jax"))
	if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
		#Most of MemPrO's compile time is hundreds of small programs, which the default 1 s threshold would skip
		config.update("jax_persistent_cache_min_compile_time_secs",0)

#Device selection: "cpu" (one XLA host device per core), "gpu", or "auto" (GPU if JAX can see one)
#On GPU no_cpu becomes the number of GPUs and each GPU minimises a whole batch of configurations with vmap
device_choice = os.environ.get("MEMPRO_DEVICE","auto").lower()
if device_choice not in ["auto","cpu","gpu"]:
	raise SystemExit("ERROR: -dev must be one of auto, cpu, gpu (got "+device_choice+")")
use_gpu = False
#Don't let JAX grab 75% of GPU memory up front (MemPrO needs little and GPU nodes are often shared)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
if device_choice == "cpu":
	config.update("jax_platforms","cpu")
else:
	try:
		gpus = jax.devices("gpu")
	except RuntimeError:
		gpus = []
	if len(gpus) > 0:
		use_gpu = True
		no_cpu = len(gpus)
	elif device_choice == "gpu":
		raise SystemExit('ERROR: -dev gpu was requested but JAX cannot see a GPU. Install GPU support with: pip install "mempro[gpu]"')
config.update("jax_platform_name","gpu" if use_gpu else "cpu")

#Auto sharding (the default up to JAX 0.6) lets XLA infer gather/scatter shardings; newer JAX defaults to Explicit
mesh = jax.make_mesh((no_cpu,1), ('x', 'y'), axis_types=(jax.sharding.AxisType.Auto,)*2)
mesh0 = jax.make_mesh((no_cpu,), ('x'), axis_types=(jax.sharding.AxisType.Auto,))
sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x', 'y'))
sharding0 = jax.sharding.NamedSharding(mesh0, jax.sharding.PartitionSpec('x'))
devices = jax.devices()

# BEGIN SIDEDNESS (also read by tests/test_sidedness.py; keep this block self-contained, using only numpy)
# Which way up a membrane protein goes (-side auto). The membrane does not tell MemPrO which side is which, so the
# output is turned over (180 degrees about x) where the protein shows its sides the wrong way up. The convention is
# Insane4MemPrO's: -u is the extracellular (non-cytoplasmic) side, -l the cytoplasmic one, at -z, in every membrane
# (in an organelle the side positive-inside points to, e.g. the matrix or stroma; in the outer membrane, the periplasm).
# Proteins with beta-barrels or lipid anchors but no helices across the membrane (outer-membrane proteins and
# lipoproteins), strongest rule first:
#   lipid anchors (triacyl Cys and the like) sit in the periplasmic leaflet of the outer membrane;
#   the last strand of a beta-barrel runs into the periplasm (the C-terminal beta-signal BAM recognises), so where
#   a barrel chain finally leaves the membrane is periplasmic;
#   only if neither applies: a beta-barrel's extracellular loops are longer than its periplasmic turns (at least
#   SIDE_LOOP_RATIO times, by median). TolC breaks this rule (its periplasmic "loops" are the helical tube), which is
#   why it only decides when the C-terminal rule cannot.
# Helical membrane proteins: positive-inside. Lys and Arg within SIDE_FLANK of the membrane are on the cytoplasmic
# side, if one side has at least SIDE_PI_RATIO times as many and SIDE_PI_MIN more. A lipid anchor does not say which
# side a helical protein faces, as it is periplasmic in either membrane (-l in the outer, -u in the inner).
# Where these rules are not met, the weaker evidence still decides, with a warning that it is low-confidence: any
# difference in loop length, then in Lys/Arg near each face (beta-barrels), or in Lys/Arg (helical proteins). A
# protein left as found would be as likely to be wrong, so only one with no evidence at all (no difference) or whose
# anchors and C-terminal strands disagree is left as MemPrO places it, also with a warning.
import numpy as np

SIDE_LIPID_ANCHORS = {"CYST","CYSD","CYSP","CYSM","CYSK","CYSL","CYSF","CYSG","GLYM"}
# Side chain beads/atoms of Cys and Gly: a CYS*/GLY* residue with others carries a lipid
SIDE_ANCHOR_SIDE = {"CYS":{"SC1","CB","SG"},"GLY":set()}
SIDE_BACKBONE = {"N","CA","C","O","OXT","BB","HN","H","HA"}
# Distance between backbone beads two residues apart (A): about 5.5 in a helix, 6.5 in a strand
SIDE_STRAND_RISE = 6.0
# Consecutive backbone beads are 3.5-3.9 A apart: a longer step is a chain break or missing residues (martinize2
# -merge all numbers merged chains straight through, so chain letters and numbers alone do not show where chains end)
SIDE_BREAK = 7.0
# A segment whose next segment starts within SIDE_GAP (A) on the same side of the membrane ends at missing residues
# (a gap in a loop, usually a disordered extracellular one), not at a chain end
SIDE_GAP = 40.0
# Membrane backbone beads a segment needs before it counts as part of a barrel
SIDE_MIN_TM = 10
SIDE_LOOP_RATIO = 1.5
# Positive-inside: Lys/Arg backbone beads within SIDE_FLANK (A) beyond the hydrophobic core on each side
SIDE_FLANK = 10.0
SIDE_PI_RATIO = 2.0
SIDE_PI_MIN = 3

def membrane_passes(z,half):
	"""How many times a backbone segment (heights z, midplane at 0) passes through the membrane's core: moves from below
	-half/2 to above +half/2 or back. A domain that dips into the membrane from one side never passes; a barrel's
	strands pass even where their turns stay within the hydrophobic thickness (outer membranes are thinner than the
	membrane fitted)."""
	state,n = 0,0
	for v in z:
		s_ = 1 if v > half/2 else (-1 if v < -half/2 else 0)
		if s_:
			if state and s_ != state:
				n += 1
			state = s_
	return n

def membrane_side(xyz,atomnames,resnames,resnums,chains,half):
	"""
	Which way up a membrane protein should be, from its beads (xyz in A, membrane midplane at z = 0, half the
	hydrophobic thickness in A). Returns (side, reasons, warning): side is 1 (the -l side already at -z), -1 (turn it
	over) or 0 (no evidence, or the rules disagree); reasons lists the evidence; warning is set when the decision is
	low-confidence or none was made.
	"""
	xyz = np.asarray(xyz,dtype=float)
	atomnames = [str(a).strip() for a in atomnames]
	resnames = [str(r).strip() for r in resnames]
	resnums = [int(r) for r in resnums]
	chains = [str(c) for c in chains]
	residue = list(zip(np.cumsum([0]+[int(c != pc or r < pr) for c,pc,r,pr in zip(chains[1:],chains[:-1],resnums[1:],resnums[:-1])]).tolist(),resnums))
	sign = lambda down,up: 0 if down == up else (1 if down > up else -1)
	reasons,strong = [],{}

	# Lipid anchors in or near the membrane (used below unless the protein crosses the membrane with helices)
	lipid = {}
	for i,(a,r,key) in enumerate(zip(atomnames,resnames,residue)):
		if a in SIDE_BACKBONE or a.startswith("H"):
			continue
		named = r in SIDE_LIPID_ANCHORS and a not in SIDE_ANCHOR_SIDE.get(r[:3],set())
		extra = len(r) == 4 and r[:3] in SIDE_ANCHOR_SIDE and a not in SIDE_ANCHOR_SIDE[r[:3]]
		if named or extra:
			lipid.setdefault(key,[]).append(xyz[i,2])
	anchor_z = [np.mean(z) for z in lipid.values() if abs(np.mean(z)) < half+10]

	# Backbone segments, split at chain breaks; the beta-strand segments that cross the membrane
	bb = np.array([i for i,a in enumerate(atomnames) if a in ("BB","CA")],dtype=int)
	exits,loops,helices,barrels = [0,0],{1:[],-1:[]},0,0
	if len(bb) > 2:
		p = xyz[bb]
		new = np.r_[True,(np.linalg.norm(np.diff(p,axis=0),axis=1) > SIDE_BREAK)|(np.diff(np.array(resnums)[bb]) < 0)|(np.array(chains)[bb][1:] != np.array(chains)[bb][:-1])]
		seg = np.cumsum(new)
		starts_at = {s_:p[np.where(seg == s_)[0][0]] for s_ in np.unique(seg)}
		for s_ in np.unique(seg):
			q = p[seg == s_]
			z = q[:,2]
			nxt = starts_at.get(s_+1)
			gap_end = nxt is not None and np.linalg.norm(nxt-q[-1]) < SIDE_GAP and np.sign(nxt[2]) == np.sign(q[-1,2]) and abs(q[-1,2]) > half
			tm = np.abs(z) < half
			if tm.sum() < SIDE_MIN_TM:
				continue
			pair = tm[2:]&tm[:-2]
			if pair.sum() < SIDE_MIN_TM//2:
				continue
			# Passes through the membrane's core (membrane_passes). A domain that only dips into the membrane from one
			# side (the cytochrome of a photosynthetic reaction centre, 5M7L) is no evidence of how the protein
			# crosses it.
			passes = membrane_passes(z,half)
			if not passes:
				continue
			if np.median(np.linalg.norm(q[2:]-q[:-2],axis=1)[pair]) < SIDE_STRAND_RISE:
				helices += passes
				continue
			barrels += passes
			# Where the segment last leaves the membrane, if it ends at a chain end and does leave (one ending in the
			# membrane, or at missing residues, says nothing about the C-terminus)
			last = np.where(tm)[0][-1]
			if last+1 < len(z) and not gap_end:
				exits[0 if np.mean(z[last+1:]) < 0 else 1] += 1
			# Loops: runs outside the membrane between two passes through it
			out = np.r_[False,~tm,False]
			starts,ends = np.where(np.diff(out.astype(int)) == 1)[0],np.where(np.diff(out.astype(int)) == -1)[0]
			for i,j in zip(starts,ends):
				if i > 0 and j < len(z):
					loops[1 if np.mean(z[i:j]) > 0 else -1].append(j-i)
	#Positive-inside counts
	kr = np.array([i for i in bb if resnames[i] in ("LYS","ARG")],dtype=int)
	kz = xyz[kr,2] if len(kr) else np.zeros(0)
	kr_up = int(((kz > half)&(kz < half+SIDE_FLANK)).sum())
	kr_down = int(((kz < -half)&(kz > -half-SIDE_FLANK)).sum())
	kr_note = "%d Lys/Arg within %.0f nm of the membrane at -z, %d at +z"%(kr_down,SIDE_FLANK/10,kr_up)
	low = "low-confidence (%s)"
	none = "no evidence for which side is which; orientation kept"

	# Helical unless strand passes outnumber helical ones: one irregular, extended crossing among many helices (an
	# RC-LH1 complex, 9K3Q) does not make a helical protein a beta-barrel
	if helices and helices >= barrels:
		reasons.append("helical: "+kr_note)
		if max(kr_up,kr_down) >= SIDE_PI_RATIO*min(kr_up,kr_down) and abs(kr_up-kr_down) >= SIDE_PI_MIN:
			return sign(kr_down,kr_up),reasons,None
		if kr_up != kr_down:
			return sign(kr_down,kr_up),reasons,low%"few Lys/Arg, or nearly as many on each side"
		return 0,reasons,none

	if anchor_z:
		down = sum(z < 0 for z in anchor_z)
		reasons.append("%d lipid anchor(s) at -z, %d at +z"%(down,len(anchor_z)-down))
		if sign(down,len(anchor_z)-down):
			strong["anchors"] = sign(down,len(anchor_z)-down)
	if exits[0] or exits[1]:
		reasons.append("%d beta-barrel chain end(s) leave the membrane towards -z, %d towards +z"%tuple(exits))
		if sign(*exits):
			strong["barrel"] = sign(*exits)

	if len(set(strong.values())) > 1:
		return 0,reasons,"the lipid anchors and the beta-barrel C-terminal strands disagree on which side is periplasmic"
	if strong:
		return list(strong.values())[0],reasons,None
	if loops[1] and loops[-1]:
		up,down = np.median(loops[1]),np.median(loops[-1])
		reasons.append("beta-barrel loops %.0f residues at +z, %.0f at -z (median)"%(up,down))
		if max(up,down) >= SIDE_LOOP_RATIO*max(min(up,down),1):
			return (1 if up > down else -1),reasons,None
		if up != down:
			return (1 if up > down else -1),reasons,low%"loops and turns of similar length"
	if barrels or anchor_z:
		reasons.append(kr_note)
		if kr_up != kr_down:
			return sign(kr_down,kr_up),reasons,low%"from Lys/Arg alone"
	return 0,reasons,none
# END SIDEDNESS

#This is a class that deals with the pdb files and all construction of position arrays
class PDB_helper:
	def __init__(self,fn,use_weights,build_no,ranges,lsurf,def_surf):
		#A list to help with getting the correct bead types from a cg pdb
		self.beads = ResToBead
		self.beadtype_index = 0
		self.fn = fn
		self.use_weights = use_weights
		self.build_no = build_no
		self.ranges = ranges
		self.lsurf = lsurf
		self.def_surf = def_surf
		
		#Placeholder vars
		self.surface = 0
		self.spheres = 0
		self.surface_poses = 0
		self.bead_types = 0
		self.surf_b_vals = 0
		self.poses = 0
		self.all_poses = 0
		self.b_vals = 0
		self.map_to_beads = 0
		self.normals = 0
		self.all_bead_types = 10
		
		#We need the following two methods to tell jax what is and what is not static
	def _tree_flatten(self):
		children = (self.surface,self.spheres,self.surface_poses,self.bead_types,self.surf_b_vals,self.poses,self.all_poses,self.b_vals,self.map_to_beads,self.normals,self.all_bead_types)
		aux_data = {"Beads":self.beads,"fn":self.fn,"weights":self.use_weights,"Build_no":self.build_no,"ranges":self.ranges,"Lsurf":self.lsurf,"Dsurf":self.def_surf}
		return (children,aux_data)
	
	@classmethod
	def _tree_unflatten(cls,aux_data,children):
		obj = cls(aux_data["fn"],aux_data["weights"],aux_data["Build_no"],aux_data["ranges"],aux_data["Lsurf"],aux_data["Dsurf"])
		obj.surface = children[0]
		obj.spheres = children[1]
		obj.surface_poses = children[2]
		obj.bead_types = children[3]
		obj.surf_b_vals = children[4]
		obj.poses = children[5]
		obj.all_poses = children[6]
		obj.b_vals = children[7]
		obj.map_to_beads = children[8]
		obj.normals = children[9]
		obj.all_bead_types = children[10]
		return obj

		
		
	def in_ranges(self,num):
		for i in self.ranges:
			if(i[1] > num >= i[0]):
				return True
		return False
	#detects format of input
	def detect_atomistic(self):
		lfile = open(os.path.join(self.fn),"r")
		content = lfile.read()
		lfile.close()
		content = content.split("\n")
		for c in content:
			if(len(c) > 46):
				if("[" not in c and c[:4]=="ATOM"):	
					bead = c[12:17].strip()
					if(bead in ["BB","SC1","SC2","SC3","SC4","SC5"]):
						return False
		return True
	
	# Converts an atomistic residue to a coarse-grained representation.
	#This is by no means a good coarse graining but as there is no MD involved and only approximate locations are needed
	#this is good enough. Orientations using this CG rep and a Martinized CG rep are very similar.
	def convert_to_cg(self,res_type,poses,b_vals,atom_types):
		if(res_type == 20):
			num = 1
			atom_to_bead = atom_types
		else:
			atom_to_bead = AtomsToBead[res_type]
			num = len(atom_to_bead)
		
		reses = np.zeros(num)+res_type
		beads_pos = np.zeros((num,3))
		avs = np.zeros(num)
		bead_types = np.zeros(num)
		new_bvals = np.zeros(num)
		map_to_beads = np.zeros(len(poses))
		for i in range(num):
			bead_types[i] = Beadtype[self.beads[res_type][i]]
		for i,xi in enumerate(poses):
			#print("here",atom_types[i])
			for k in range(num):
				if(atom_types[i] in atom_to_bead[k]):
					beads_pos[k] += xi
					avs[k] += 1
					new_bvals[k] += b_vals[i]
					map_to_beads[i] = k
		bad = []
		good = []
		for i in range(num):
			if(avs[i] != 0):
				beads_pos[i] /= avs[i]
				new_bvals[i] /= avs[i]
				good.append(i)
			else:
				bad.append(i)
		if(len(good)==0):
			pass
		for i in bad:
			beads_pos[i] = np.mean(beads_pos[good],axis=0)
			new_bvals[i] = np.mean(new_bvals[good])
		return np.array(beads_pos),np.array(bead_types),np.array(reses),np.array(new_bvals),map_to_beads


	# Loads an atomistic PDB into a coarse-grained representation.
	def load_atomistic_pdb(self):
		self.reses = []
		self.poses = np.empty((0,3))
		self.bead_types = np.empty((0))
		self.b_vals = []
		self.map_to_beads = np.empty(0)
		reses2 = []
		poses2 = []
		self.all_poses = []
		atom_types = []
		b_vals2 = []
		lfile = open(os.path.join(self.fn),"r")
		content = lfile.read()
		lfile.close()
		content = content.split("\n")
		prev_atom_num = -1
		for c in content:
			if(len(c) > 46):
				if("[" not in c and c[:4]=="ATOM"):	
					res = c[17:21].strip()
					bead = c[12:17].strip()
					zpos = c[46:54]
					ypos = c[38:46]
					xpos = c[30:38]
					b_val = float(c[60:66].strip())
					atom_num = int(c[22:26].strip())
					pos = np.array([float(xpos.strip()),float(ypos.strip()),float(zpos.strip())])
					if(not np.any(np.isnan(pos))):
						if(res not in Reses.keys()):
							res = "UNK" 
						self.all_poses.append(pos)
						if(atom_num == prev_atom_num):
							atom_types.append(bead)
							reses2.append(Reses[res])
							poses2.append(pos)
							if(self.ranges.size != 0):
								if(self.in_ranges(atom_num)):
									b_vals2.append(1.0)
								else:
									b_vals2.append(0)
							else:
								b_vals2.append(b_val)
						elif(prev_atom_num != -1):
							bead_pos,bead_types2,reses3,b_vals2,m2b = self.convert_to_cg(reses2[0],poses2,b_vals2,atom_types)
							self.map_to_beads = np.concatenate((self.map_to_beads,m2b+self.bead_types.shape[0]))	
							self.poses =np.concatenate((self.poses,bead_pos))
							self.bead_types = np.concatenate((self.bead_types,bead_types2))
							self.reses = np.concatenate((self.reses,reses3))
							self.b_vals = np.concatenate((self.b_vals,b_vals2))		
							reses2 = []
							poses2 = []
							b_vals2 = []
							atom_types = []
							atom_types.append(bead)
							reses2.append(Reses[res])
							poses2.append(pos)
							if(self.ranges.size != 0):
								if(self.in_ranges(atom_num)):
									b_vals2.append(1.0)
								else:
									b_vals2.append(0)
							else:
								b_vals2.append(b_val)
						else:
							atom_types.append(bead)
							reses2.append(Reses[res])
							poses2.append(pos)
							if(self.ranges.size != 0):
								if(self.in_ranges(atom_num)):
									b_vals2.append(1.0)
								else:
									b_vals2.append(0)
							else:
								b_vals2.append(b_val)
						prev_atom_num = atom_num
		 
		bead_pos,bead_types2,reses3,b_vals2,m2b = self.convert_to_cg(reses2[0],poses2,b_vals2,atom_types)
		self.map_to_beads = np.concatenate((self.map_to_beads,m2b+self.bead_types.shape[0]))	
		self.poses =np.concatenate((self.poses,bead_pos))
		self.bead_types = np.concatenate((self.bead_types,bead_types2))
		self.reses = np.concatenate((self.reses,reses3))
		self.b_vals = np.concatenate((self.b_vals,b_vals2))	
		#Done in NumPy (eager JAX operations would each be compiled for this protein's numbers of beads and atoms)
		fdt = jnp.zeros(0).dtype
		self.poses = np.asarray(self.poses,dtype=fdt)
		self.all_poses = np.asarray(np.array(self.all_poses),dtype=fdt)
		pos_mean = np.mean(self.poses,axis=0)
		self.poses = jnp.asarray(self.poses - pos_mean)
		self.all_poses = jnp.asarray(self.all_poses - pos_mean)
		self.reses = jnp.asarray(self.reses)
		self.bead_types = jnp.asarray(self.bead_types)
		self.b_vals = np.asarray(self.b_vals,dtype=fdt)
		self.b_vals = jnp.asarray(self.b_vals/np.max(self.b_vals+1e-9))
		return pos_mean		
		

	def load_cg_pdb(self):
		self.reses = []
		self.poses = []
		self.bead_types = []
		self.b_vals = []

		# Read PDB content
		with open(os.path.join(self.fn), "r") as lfile:
			content = lfile.read().split("\n")

		# Group consecutive atom lines into residues. A residue ends when the residue name, chain or
		# number changes, so repeated residue numbers in a chain (e.g. martinize2's default
		# renumbering of multi-chain proteins) stay separate residues. write_oriented() writes one
		# line per bead in file order, so there must be exactly one bead per valid ATOM line.
		residues = []
		prev_key = None
		for c in content:
			if len(c) > 54 and "[" not in c and c.startswith("ATOM"):
				key = (c[17:21].strip(), c[21].strip(), c[22:27])
				if key != prev_key:
					residues.append((key[0], int(c[22:26].strip()), []))
					prev_key = key
				residues[-1][2].append(c)

		for resname, resid, atoms in residues:
			if resname not in Reses:
				print(f"Unknown residue {resname}, using UNK")
				resname = "UNK"
			res_index = Reses[resname]
			bead_list = ResToBead[res_index]

			# Collect atom positions
			atom_pos_list = []
			atom_bval_list = []
			atom_names = []

			for c in atoms:
				try:
					x = float(c[30:38].strip())
					y = float(c[38:46].strip())
					z = float(c[46:54].strip())
					b = float(c[60:66].strip())
					pos = np.array([x, y, z])

					if not np.any(np.isnan(pos)):
						atom_pos_list.append(pos)
						atom_bval_list.append(b)
						atom_names.append(c[12:16].strip())
				except ValueError:
					continue

			if len(atom_pos_list) == 0:
				print(f"Skipping residue {resname} {resid} due to no valid positions.")
				continue

			if resname == "UNK":
				res_bead_types = ["GHOST"]*len(atom_pos_list)
			elif len(bead_list) == len(atom_pos_list):
				res_bead_types = bead_list
			else:
				# Match beads by Martini name (BB, SC1, SC2, ...), falling back to file order
				print(f"Mismatch in bead count vs atom count for {resname} {resid}. Expecting {len(bead_list)}, found {len(atom_pos_list)}. Matching beads by name.")
				res_bead_types = []
				for j, name in enumerate(atom_names):
					if name == "BB":
						k = 0
					elif name.startswith("SC") and name[2:].isdigit():
						k = int(name[2:])
					else:
						k = j
					res_bead_types.append(bead_list[min(k, len(bead_list)-1)])

			in_range = self.ranges.size != 0 and self.in_ranges(resid)
			for bead_type, pos, b_val in zip(res_bead_types, atom_pos_list, atom_bval_list):
				bead_index = Beadtype.get(bead_type, -1)
				if bead_index == -1:
					raise ValueError(f"Unknown bead type: {bead_type}")
				self.bead_types.append(bead_index)
				self.reses.append(res_index)
				self.poses.append(pos)

				if self.ranges.size != 0:
					self.b_vals.append(1.0 if in_range else 0.0)
				else:
					self.b_vals.append(b_val)

		# Convert to JAX arrays (worked out in NumPy, as eager JAX operations would each be compiled for this size)
		fdt = jnp.zeros(0).dtype
		self.poses = np.asarray(self.poses,dtype=fdt)
		pos_mean = np.mean(self.poses, axis=0)
		self.poses = jnp.asarray(self.poses - pos_mean)

		self.reses = jnp.asarray(self.reses)
		self.bead_types = jnp.asarray(self.bead_types)
		self.b_vals = np.asarray(self.b_vals,dtype=fdt)
		self.b_vals = jnp.asarray(self.b_vals/np.max(self.b_vals + 1e-9))

		self.all_poses = self.poses
		self.map_to_beads = np.arange(self.poses.shape[0])

		return pos_mean



	#loads a pdb
	def load_pdb(self):
		if(self.detect_atomistic()):
			print("Atomistic file detected")
			if(self.build_no > 0):
				print("WARNING: Cannot build a CG-System for MD with atomistic input")
			self.build_no = 0
			pos_mean = self.load_atomistic_pdb()
		else:
			print("Coarse Grained file detected")
			pos_mean = self.load_cg_pdb()
		#Setting read b-vals to 1 if not using weights
		if(not self.use_weights and self.ranges.size == 0):
			self.b_vals = jnp.asarray(np.ones(self.b_vals.shape,dtype=self.b_vals.dtype))
		return pos_mean

	### Beginning of code for getting the surface of the coarse-grained protein ###

	#We create a sphere using a fibonacci spiral lattice to ensure a even distribution 
	def create_ball(self,brad,bsize):
		self.ball = jnp.zeros((bsize,3))
		gr = (1+jnp.sqrt(5))/2
		def ball_fun_3(ball,ind):
			phi = jnp.arccos(1-2*(ind+0.5)/(bsize))
			theta = jnp.pi*(ind+0.5)*(gr)*2
			ball = ball.at[ind].set(jnp.array([brad*jnp.cos(phi),brad*jnp.sin(phi)*jnp.sin(theta),brad*jnp.sin(phi)*jnp.cos(theta)]))
			return ball, ind
			
		self.ball,_ = jax.lax.scan(ball_fun_3,self.ball,np.arange(bsize))
		return self.ball
		
	#Finds the surface beads by firing rays at the protein from random directions (around random beads) and counting
	#the beads each ray hits first, until a round of rays finds almost no new beads. points are padded to a size
	#step (get_surface): padding beads copy the last bead, so a ray hitting it hits the real bead first (ties go to
	#the lower index) and padding is never on the surface; rays are only aimed at real beads (pos_num)
	def get_surface_v2(self,points,hit_points,def_surf,pos_num):
		nnn = 5000
		nnnr = nnn%no_cpu
		nnn -= nnnr
		np_points = np.asarray(points)
		maxer = np.max(np.linalg.norm(np_points[:pos_num],axis=1))
	
		mrange = int(maxer*2+20)
		chh1 = nnn
		chh = chh1
		while chh/chh1 > 0.0025:
			if def_surf:
				dpoints = np.random.rand(nnn,2)
				dpoints[:,0] *= 2*np.pi
				dpoints[:,1] = np.pi/2
				#dpoints[:,1] -= np.pi/4
			else:
				dpoints = np.random.rand(nnn,2)*2*np.pi
			dpoints2 = np.array([[np.sin(i[0]),np.cos(i[0])*np.sin(i[1]),np.cos(i[0])*np.cos(i[1])] for i in dpoints])
			inder = np.array([np.random.randint(0,pos_num) for i in range(nnn)],dtype=int)
			fpoints = jnp.asarray((mrange*dpoints2).astype(np_points.dtype)+np_points[inder])
			direcs = jnp.asarray((-dpoints2).astype(np_points.dtype))
			start_h = int(np.sum(np.asarray(hit_points)==0))
			hit_points = fire_n_points(nnn,fpoints,direcs,points,hit_points)
			chh = start_h - int(np.sum(np.asarray(hit_points)==0))

		hit_points = np.asarray(hit_points)
		return np.where(hit_points>0,1.0,hit_points).astype(hit_points.dtype)



	@partial(jax.jit,static_argnums=3)
	def get_surface_v3(self,points,bpoints,mrad):
		srad = 4
		thresh = 0.9
		total = jnp.zeros((40,20))
		total = get_sph_circ(total,jnp.array([0,0]),jnp.pi)
		total_area = jnp.sum(total)
		#jax.debug.print("TA{x}",x=total_area)
		#Each nearby bead (closer than 3*srad) covers a circle of directions; a bead is on the surface if less than
		#thresh of its directions are covered. get_sph_circ sets cells, so overlapping circles combine as a logical OR
		def is_surf_fun(pind):
			direc = points[pind]-points[bpoints[pind]]
			dist = jnp.linalg.norm(direc,axis=1)
			angle = jnp.arccos(jnp.clip(dist/(2*srad),0,1))
			cen_y = jnp.arctan2(direc[:,2],jnp.sqrt(direc[:,0]*direc[:,0]+direc[:,1]*direc[:,1]))
			cen_x = jnp.arctan2(direc[:,1],direc[:,0])
			circles = jax.vmap(get_sph_circ,in_axes=(None,0,0))(jnp.zeros((40,20)),jnp.stack((cen_x,cen_y),axis=1),angle)
			covered = jnp.any((circles > 0)*((dist < srad*3)*(dist>1e-5))[:,None,None],axis=0)
			perc = jnp.sum(jnp.where(covered,total,0.0))/total_area
			return jnp.where(perc<thresh,1.0,0.0)
		return jax.lax.map(is_surf_fun,jnp.arange(points.shape[0]),batch_size=64)
		
	#This function gets the surface residues of a given cg protein
	#The beads are padded to a size step (pad_size, a multiple of the number of devices) so the compiled programs
	#are shared between proteins; the selections and means are done in NumPy, which compiles nothing
	def get_surface(self):
		bsize = 19#19#38
		brad = 4
		self.create_ball(brad,bsize)
		pos_num = self.poses.shape[0]
		new_num = pad_size(pos_num)
		new_num = no_cpu*int(np.ceil(new_num/no_cpu))
		
		np_poses = np.asarray(self.poses)
		padded = np.concatenate([np_poses,np.repeat(np_poses[-1:],new_num-pos_num,axis=0)])
		valid = np.arange(new_num) < pos_num
		poses = jnp.asarray(padded)
		
		#Calculating normals at each point of the cg protein
		normals = surface_normals(poses,jnp.asarray(valid))
		normals = jnp.asarray(np.asarray(normals))
		surface = jnp.asarray(np.zeros((new_num,1),dtype=padded.dtype))
		
		if(self.lsurf):
			bpoints,mrad = get_binned_points(padded,16)
			is_surf = self.get_surface_v3(poses,jnp.array(bpoints),mrad).block_until_ready()
			surface = np.zeros((new_num,1),dtype=padded.dtype)
			surface[:,0] = np.asarray(is_surf)
			surface[pos_num:] = 0
		else:
			shard_points = jax.device_put(poses,sharding)
			shard_surface = jax.device_put(surface,sharding)
			surface = self.get_surface_v2(shard_points,shard_surface,self.def_surf,pos_num)
		
		#Each point on the surface had an asocciated sphere indicating directions which are exposed
		#Here we flag the directions which are free
		#A direction is free if no bead lies within 4 A of the point 4 A out along the normal plus that direction
		spheres = np.asarray(free_directions(poses,normals,jnp.asarray(surface),self.ball))
		
		surface = np.asarray(surface)[:pos_num,0]
		on_surf = surface == 1
		self.normals = jnp.asarray(np.asarray(normals)[:pos_num])
		self.surface = jnp.asarray(surface)
		surface_poses = np_poses[on_surf]
		ball = np.asarray(self.ball)
		#The free directions of each surface bead as vectors (flags times the directions of the ball)
		spheres = spheres[:pos_num][on_surf][:,:,None]*ball[None,:,:]
		
		np_bead_types = np.asarray(self.bead_types)
		self.all_bead_types = self.bead_types
		self.bead_types = jnp.asarray(np_bead_types[on_surf].astype(int))
		self.surf_b_vals = jnp.asarray(np.asarray(self.b_vals)[on_surf])
		
		surf_mean = np.mean(surface_poses,axis=0)
		self.surface_poses = jnp.asarray(surface_poses-surf_mean)
		self.spheres = jnp.asarray(spheres.astype(np_poses.dtype))
		self.poses = jnp.asarray(np_poses-surf_mean)
		self.all_poses = jnp.asarray(np.asarray(self.all_poses)-surf_mean)
		
		
	#For perisplasm spanning proteins it starts oriented with its farthest point at [0,0,1]
	def starting_orientation(self):
		all_dists = jnp.linalg.norm(self.surface_poses,axis=1)
		max_ind = jnp.argmax(all_dists)
		far = self.surface_poses[max_ind]
		far_dir = far/jnp.linalg.norm(far)
		ang2 = jnp.arccos(jnp.dot(far_dir,jnp.array([0,0,1])))
		far_projxy = far_dir.at[2].set(0)
		far_projxy /= jnp.linalg.norm(far_projxy)
		ang1 = jnp.arccos(jnp.dot(far_projxy,jnp.array([0,1,0])))
		self.surface_poses = position_point_jit(0,-ang1,ang2,self.surface_poses)
		self.poses = position_point_jit(0,-ang1,ang2,self.poses)
		self.all_poses = position_point_jit(0,-ang1,ang2,self.all_poses)
		self.spheres = rotate_spheres(0,-ang1,ang2,self.spheres)
	
		
	def starting_orientation_v2(self):
		#Index and mean work in NumPy (compiles nothing); the rotations are padded (position_point_jit)
		sp = np.asarray(self.surface_poses)
		all_dists = np.linalg.norm(sp,axis=1)
		max_ind = np.argmax(all_dists)
		max_inds = np.argsort(all_dists,kind="stable")
		far = sp[max_ind]
		
		all_dists2 = np.linalg.norm(sp-far,axis=1)
		min_inds = np.argsort(all_dists2,kind="stable")
		
		allowed1 = min_inds[all_dists2[min_inds]<np.linalg.norm(far)]
		
		allowed2 = max_inds[all_dists[max_inds]>np.linalg.norm(far)*0.85]
		all_allowed = np.intersect1d(allowed1,allowed2)
		
		
		far = np.mean(sp[all_allowed],axis=0)
		far_dir = far/np.linalg.norm(far)
		ang2 = np.arccos(np.dot(far_dir,np.array([0,0,1],dtype=sp.dtype)))
		far_projxy = far_dir.copy()
		far_projxy[2] = 0
		far_projxy /= np.linalg.norm(far_projxy)
		ang1 = np.arccos(np.dot(far_projxy,np.array([0,1,0],dtype=sp.dtype)))
		
		self.surface_poses = position_point_jit(0,-ang1,ang2,self.surface_poses).block_until_ready()
	
		self.poses = position_point_jit(0,-ang1,ang2,self.poses).block_until_ready()
	
		self.all_poses = position_point_jit(0,-ang1,ang2,self.all_poses).block_until_ready()
		
		self.spheres = rotate_spheres(0,-ang1,ang2,self.spheres)
		
		return 0
	
	#Use for testing different input orientations
	def test_start(self,new_pos):
		in_depth,ang1,ang2 = new_pos
		self.surface_poses = position_point_jit(in_depth,ang1,ang2,self.surface_poses)
		self.poses = position_point_jit(in_depth,ang1,ang2,self.poses)
		self.all_poses = position_point_jit(in_depth,ang1,ang2,self.all_poses)
		self.spheres = rotate_spheres(0,ang1,ang2,self.spheres)
		
	#Turns the protein (positions, surface, spheres and normals) so its long axis, the first principal axis of its
	#surface beads, lies along z. -dm estimates the membranes' starting separation and depth along z before
	#minimising, so a complex spanning the periplasm must lie roughly along z for any start to begin near the right
	#separation (MacAB-TolC along z oriented, the same complex lying at 46 degrees to z did not)
	#normals: the membrane normals its transmembrane segments give, if any. Where the long axis is over AXIS_MISS degrees
	#from all of them, the first is put along z instead: two gap junction channels side by side (38KI) are as wide as they
	#are tall, and were laid on their side. Returns the angle turned through, and whether the segments were used
	def align_long_axis(self,normals=()):
		p = np.asarray(self.surface_poses,dtype=float)
		p = p-p.mean(axis=0)
		evals,evecs = np.linalg.eigh(p.T@p)
		axis = evecs[:,-1]
		by_segments = len(normals) > 0 and np.max(np.abs(np.asarray(normals)@axis)) < np.cos(np.radians(AXIS_MISS))
		if by_segments:
			axis = np.asarray(normals[0],dtype=float)
		if axis[2] < 0:
			axis = -axis
		v = np.cross(axis,[0.0,0.0,1.0])
		s,c = np.linalg.norm(v),float(axis[2])
		if s < 1e-12:
			return 0.0,by_segments
		vx = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
		rot = np.asarray(np.eye(3)+vx+vx@vx*((1-c)/s**2),dtype=np.asarray(self.surface_poses).dtype)
		turn = lambda x: jnp.asarray(np.einsum("...j,ij->...i",np.asarray(x),rot))
		self.surface_poses = turn(self.surface_poses)
		self.poses = turn(self.poses)
		self.all_poses = turn(self.all_poses)
		self.spheres = turn(self.spheres)
		if np.ndim(self.normals) >= 1 and np.shape(self.normals)[-1] == 3:
			self.normals = turn(self.normals)
		return float(np.degrees(np.arccos(min(1.0,c)))),by_segments

	def align_symmetry_axis(self,axis):
		axis = np.asarray(axis,dtype=float)
		axis /= np.linalg.norm(axis)
		target = np.array([0.0,0.0,1.0])
		c = float(np.clip(np.dot(axis,target),-1.0,1.0))
		if c < -1.0+1e-12:
			rot = np.diag([1.0,-1.0,-1.0])
		else:
			v = np.cross(axis,target)
			vx = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
			rot = np.eye(3)+vx+vx@vx/(1.0+c)
		turn = lambda x: jnp.asarray(np.einsum("...j,ij->...i",np.asarray(x),rot))
		self.surface_poses = turn(self.surface_poses)
		self.poses = turn(self.poses)
		self.all_poses = turn(self.all_poses)
		self.spheres = turn(self.spheres)
		if np.ndim(self.normals) >= 1 and np.shape(self.normals)[-1] == 3:
			self.normals = turn(self.normals)
		return float(np.degrees(np.arccos(c)))

	def recenter_bvals(self):
		#Mean of the surface beads with a weight (b-value) of at least 1e-5, in NumPy
		sp = np.asarray(self.surface_poses)
		use = np.asarray(self.surf_b_vals) >= 1e-5
		surf_mean = np.sum(sp[use],axis=0)/np.sum(use)
		self.surface_poses = jnp.asarray(sp-surf_mean)
		self.poses = jnp.asarray(np.asarray(self.poses)-surf_mean)
		self.all_poses = jnp.asarray(np.asarray(self.all_poses)-surf_mean)
	
	def get_data(self):		
		return (self.surface,self.spheres,self.surface_poses,self.bead_types,self.surf_b_vals,self.poses,self.all_poses,self.b_vals,self.build_no,np.array(self.map_to_beads,dtype=int),self.normals,self.all_bead_types)
		
#This is the main orientation class
class MemBrain:
	def __init__(self,data,int_data,peri,force_calc,pg_layer_pred,mem_data,gcurv,dbmem,write_bfac,rank_sort,symmetry_constraint=False):
		#We use interactions strengths from martini using a POPE(Q4p)/POPG(P4)/POPC(Q1)? lipid as a template
		self.int_data = int_data
		self.W_B_mins = int_data[0]
		self.LH1_B_mins = int_data[1]
		self.LH2_B_mins = int_data[2]
		self.LH3_B_mins = int_data[3]
		self.LH4_B_mins = int_data[4]
		self.LT1_B_mins = int_data[5]
		self.LT2_B_mins = int_data[6]
		self.Charge_B_mins =int_data[7]
		
		
		self.mem_data = mem_data
		
		self.charge_mult = mem_data[0]
		self.charge_mult_om = mem_data[1]

		#These values are hyper parameters for the minimisation algorithm. The values here were found mostly by trial and error
		# It is not recommended to change these.
		self.gamma_val = 0.999
		self.lr_pos = 4e-5
		self.lr_heights = 0.025
		self.lr_cens = 0.02
	
		#We need to define the PG layer differently (as it is outdated)
		self.pg_layer = -jnp.array([4.61,4.61,4.64,5.0,2.62,5.0,2.66,2.89,2.89,2.71,4.64,4.32,4.88,4.88,4.64,4.64,4.71,4.71,3.28,3.28,5.0,4.61,0.0])
		self.pg_charge = 0.008
		self.pg_water = -jnp.array([5.0,5.0,4.5,5.6,2.3,5.6,2.7,3.1,3.1,2.7,4.5,4.5,5.6,5.6,4.5,4.5,5.6,5.6,3.1,3.1,5.6,5.0,0.0])
		self.pg_thickness = 40
		self.sheet_charge = 0.000016
		
		#We now define the structure of the membrane (Possibly can be defined in an input file in future)
		self.memt_tails = mem_data[2]
		self.memt_heads = 10.0
		self.memt_total = self.memt_tails+self.memt_heads
		
		h1_w = self.memt_heads/6.0
		h2_w = self.memt_heads/6.0
		h3_w = self.memt_heads/6.0
		
		l_w = self.memt_tails
		meml = -l_w/2.0 -h1_w -h2_w-h3_w
		self.mem_structure_im = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
		self.mem_structure = self.mem_structure_im.copy()
		
		self.memt_tails_om = mem_data[3]
		self.memt_heads_om = 10.0
		self.memt_total_om = self.memt_tails_om+self.memt_heads_om
		
		h1_w_om = self.memt_heads_om/6.0
		h2_w_om = self.memt_heads_om/6.0
		h3_w_om = self.memt_heads_om/6.0
		
		l_w_om = self.memt_tails_om
		meml_om = -l_w_om/2.0 -h1_w_om -h2_w_om-h3_w_om
		self.mem_structure_om = jnp.array([meml_om,meml_om+h1_w_om,meml_om+h2_w_om+h1_w_om,meml_om+h2_w_om+h1_w_om+h3_w_om,meml_om+h2_w_om+h1_w_om+h3_w_om+l_w_om,meml_om+h2_w_om+h1_w_om+2*h3_w_om+l_w_om,meml_om+2*h2_w_om+h1_w_om+2*h3_w_om+l_w_om,meml_om+2*h2_w_om+2*h1_w_om+2*h3_w_om+l_w_om])
		self.mem_struture_dm = [self.mem_structure_im,self.mem_structure_om]
		
		
		#Here we set all the data produced by PDB_Helper
	
		self.data = data
		pad_num(data[0])
		self.surface = data[0]
		self.spheres = data[1]
		self.surface_poses = data[2]
		self.bead_types = data[3]
		self.surf_b_vals = data[4]
		self.poses = data[5]
		self.all_poses = data[6]
		self.b_vals = data[7]
		self.map_to_beads = data[9]
		
		
		#We need a flag for peripheral proteins
		self.peri = peri
		
		# A flag for performing force calculations.
		self.force_calc  = force_calc
		
		#We need to flag if a curvature minimisation has occurred
		self.curva = False
		
		#A flag for predicting the PG cell wall
		self.pg_layer_pred = pg_layer_pred
		
		#Flag for membrane thickness optimisation
		self.gcurv = gcurv
		
		#flag for dm
		self.dbmem = dbmem
		
		#flag to write pots to bfacs
		self.write_bfac = write_bfac
		
		self.rank_sort = rank_sort
		self.symmetry_constraint = symmetry_constraint
		
		self.build_no = data[8]
		
		#We define some fixed values for curvature minimisation
		self.numa = 25
		self.numb = 25
		self.cut_a = 12
		self.cut_b = 12
		self.nums = 5
		self.lss_a = jnp.array([0.03]*self.numa)
		self.lss_b = jnp.array([0.03]*self.numb)#0.03
		
		
		#We define some values for limiting curvature mins (Memory/Speed reasons)
		self.only_top = 10000
		self.red_cpus = no_cpu

		
		# Placeholder variables: TODO remove variables no longer in use.
		self.no_mins=0
		self.result_grid = jnp.zeros((1,1))
		self.start_grid = jnp.zeros((1,1))
		self.minima = jnp.zeros((1,8))
		self.pg_poses=0
		self.all_areas=0
		self.re_rank_vals = 0
		self.re_rank_pots = 0
		self.re_rank_disses = 0
		self.new_memt_im = 0
		self.new_memt_om = 0
		#Set by fit_shapes (-c): each rank's curvatures along x and y (1/A) and the turn about z that puts them there
		self.rank_shapes = None
		self.rank_turns = None
		self.shape_note = None

		self.set_padded_surface()

	#The energy is evaluated on copies of the surface arrays padded to one of a few fixed sizes (pad_size), so the
	#compiled programs depend only on that size and are reused across proteins (from the persistent cache, or in
	#memory with -batch). A padding bead is a copy of the last surface bead with zero weight and no free directions,
	#so it adds exactly nothing to the potential or its gradient and leaves the extent of the protein unchanged.
	#The unpadded arrays (surface_poses, spheres, bead_types, surf_b_vals) are kept for everything outside the energy.
	def set_padded_surface(self):
		n = int(self.surface_poses.shape[0])
		size = pad_size(n)
		self.n_surf = n
		print("Surface beads:",n,"(padded to "+str(size)+")")
		#Built in NumPy, as eager JAX operations would each be compiled for this protein's number of surface beads
		fill = np.concatenate([np.arange(n),np.full(size-n,n-1)]).astype(int)
		sp = np.asarray(self.surface_poses)
		bt = np.asarray(self.bead_types)
		sph = np.asarray(self.spheres)
		wt = np.asarray(self.surf_b_vals)
		self.p_surface_poses = jnp.asarray(sp[fill])
		self.p_bead_types = jnp.asarray(bt[np.minimum(fill,bt.shape[0]-1)])
		p_spheres = np.zeros((size,)+sph.shape[1:],dtype=sph.dtype)
		p_spheres[:sph.shape[0]] = sph
		self.p_spheres = jnp.asarray(p_spheres)
		p_weights = np.zeros(size,dtype=wt.dtype)
		p_weights[:wt.shape[0]] = wt
		self.p_weights = jnp.asarray(p_weights)
		self.p_valid = jnp.asarray(np.arange(size) < n)
		#calc_pot_at_z_jit weights each free direction of a bead by surf_b_vals indexed by direction (not by bead),
		#which is kept as it was; out-of-range indices take the last value, as a JAX gather does
		self.p_dir_bvals = jnp.asarray(wt[np.minimum(np.arange(sph.shape[1]),wt.shape[0]-1)])

	#What JAX traces (children) and what it treats as fixed (aux_data). Every array goes in children, so programs are
	#compiled for array shapes, not values; aux_data holds only hashable settings that are the same for every protein
	#run with the same options, so traced programs are also reused in memory. Results of a run (minima etc.) are
	#children too but vary in size, so the hot programs are called through lean(), which leaves them out.
	_STATIC = ("peri","force_calc","pg_layer_pred","gcurv","dbmem","write_bfac","rank_sort","build_no",
		"symmetry_constraint",
		"memt_tails","memt_heads","memt_total","memt_tails_om","memt_heads_om","memt_total_om","charge_mult","charge_mult_om",
		"numa","numb","cut_a","cut_b","nums","only_top","red_cpus","gamma_val","lr_pos","lr_heights","lr_cens",
		"pg_charge","pg_thickness","sheet_charge")
	_ARRAYS = ("p_surface_poses","p_spheres","p_bead_types","p_weights","p_dir_bvals","p_valid",
		"W_B_mins","LH1_B_mins","LH2_B_mins","LH3_B_mins","LH4_B_mins","LT1_B_mins","LT2_B_mins","Charge_B_mins",
		"mem_structure","mem_structure_im","mem_structure_om","lss_a","lss_b","pg_layer","pg_water")
	_RESULTS = ("curva","result_grid","start_grid","minima","pg_poses","all_areas","re_rank_vals","re_rank_pots",
		"re_rank_disses","new_memt_im","new_memt_om")

	def _tree_flatten(self):
		children = tuple(getattr(self,k) for k in self._ARRAYS+self._RESULTS)
		aux_data = tuple(_hashable(getattr(self,k)) for k in self._STATIC)
		return (children,aux_data)

	@classmethod
	def _tree_unflatten(cls,aux_data,children):
		obj = object.__new__(cls)
		for k,v in zip(cls._STATIC,aux_data):
			setattr(obj,k,v)
		for k,v in zip(cls._ARRAYS+cls._RESULTS,children):
			setattr(obj,k,v)
		return obj

	#A copy without the results of the run, for the programs that do not need them (minimise_p, z_pot_graph,
	#c_pot_plot), so their inputs do not change with the number of minima found
	def lean(self):
		obj = object.__new__(type(self))
		obj.__dict__.update(self.__dict__)
		for k in self._RESULTS:
			setattr(obj,k,None)
		return obj



	### Beginning of orientation code ###
	
	#We use sigmoids to create a smoothly varying function to determine the potential of a single point
	@jax.jit
	def smjh(self,x,grad,bead_num,mem_structure):
		bd1 = (1.0-sj(x-mem_structure[0],grad))*self.W_B_mins[bead_num]+sj(x-mem_structure[0],grad)*self.LH1_B_mins[bead_num]
		bd2 = (1.0-sj(x-mem_structure[1],grad))*bd1+sj(x-mem_structure[1],grad)*self.LH2_B_mins[bead_num]
		bd3 = (1.0-sj(x-mem_structure[2],grad))*bd2+sj(x-mem_structure[2],grad)*self.LH3_B_mins[bead_num]
		bd4 = (1.0-sj(x-mem_structure[3],grad))*bd3+sj(x-mem_structure[3],grad)*self.LT1_B_mins[bead_num]
		bd5 = (1.0-sj(x-mem_structure[4],grad))*bd4+sj(x-mem_structure[4],grad)*self.LH3_B_mins[bead_num]
		bd6 = (1.0-sj(x-mem_structure[5],grad))*bd5+sj(x-mem_structure[5],grad)*self.LH2_B_mins[bead_num]
		bd7 = (1.0-sj(x-mem_structure[6],grad))*bd6+sj(x-mem_structure[6],grad)*self.LH1_B_mins[bead_num]
		bd8 = (1.0-sj(x-mem_structure[7],grad))*bd7+sj(x-mem_structure[7],grad)*self.W_B_mins[bead_num]
		return bd8-self.W_B_mins[bead_num]
		
	#There are 2 options here. One of them considers the hydration of the lipid head region the other does not. It does not seem
	#to have much of an impact; this is likely because the main driving force comes from the hydrophobicity.
	@jax.jit
	def smj(self,x,grad,bead_num,mem_structure):
		l1min = (self.W_B_mins[bead_num]+self.LH1_B_mins[bead_num]-jnp.abs(self.W_B_mins[bead_num]-self.LH1_B_mins[bead_num]))/2
		l2min = (self.W_B_mins[bead_num]+self.LH2_B_mins[bead_num]-jnp.abs(self.W_B_mins[bead_num]-self.LH2_B_mins[bead_num]))/2
		l3min = (self.W_B_mins[bead_num]+self.LH3_B_mins[bead_num]-jnp.abs(self.W_B_mins[bead_num]-self.LH3_B_mins[bead_num]))/2
		bd1 = (1.0-sj(x-mem_structure[0],grad))*self.W_B_mins[bead_num]+sj(x-mem_structure[0],grad)*l1min
		bd2 = (1.0-sj(x-mem_structure[1],grad))*bd1+sj(x-mem_structure[1],grad)*l2min
		bd3 = (1.0-sj(x-mem_structure[2],grad))*bd2+sj(x-mem_structure[2],grad)*l3min
		bd4 = (1.0-sj(x-mem_structure[3],grad))*bd3+sj(x-mem_structure[3],grad)*self.LT1_B_mins[bead_num]
		bd5 = (1.0-sj(x-mem_structure[4],grad))*bd4+sj(x-mem_structure[4],grad)*l3min
		bd6 = (1.0-sj(x-mem_structure[5],grad))*bd5+sj(x-mem_structure[5],grad)*l2min
		bd7 = (1.0-sj(x-mem_structure[6],grad))*bd6+sj(x-mem_structure[6],grad)*l1min
		bd8 = (1.0-sj(x-mem_structure[7],grad))*bd7+sj(x-mem_structure[7],grad)*self.W_B_mins[bead_num]
		return bd8-self.W_B_mins[bead_num]
		
	
	#This is a function for calculating an estimate of the potential of the PG layer at a point
	@jax.jit
	def pg_pot(self,x,grad,bead_num):
		bd1 = (1.0-sj(x+self.pg_thickness/2,grad))*self.pg_water[bead_num]+sj(x+self.pg_thickness/2,grad)*self.pg_layer[bead_num]
		bd2 = (1.0-sj(x-self.pg_thickness/2,grad))*bd1+sj(x-self.pg_thickness/2,grad)*self.pg_water[bead_num]
		return bd2-self.pg_water[bead_num]

		
	#We define new functions that let us have a double membrane (OM/IM)
	#dbmem is a static flag, so it is resolved in Python rather than traced as a cond
	@jax.jit
	def dmsj(self,x,zdist,grad,bead_num,mem_structure_im,mem_structure_om):
		if not self.dbmem:
			return self.smj(-jnp.abs(x)+zdist,grad,bead_num,mem_structure_im)
		mem_structure = jnp.where(x > 0,mem_structure_om,mem_structure_im)
		return self.smj(-jnp.abs(x)+zdist,grad,bead_num,mem_structure)
		
	#This function plots a cross section of the potential field
	def plot_potential(self,bead_num):
		ms_im = self.mem_structure_im
		ms_om = self.mem_structure_om
		zs = jnp.linspace(-30,30,500)
		xs = jnp.linspace(-30,30,10)
		vals = jnp.zeros((500,10))
		def plot_loop(vals,ind):
			vals = vals.at[ind].set(self.dmsj(zs[ind],0,2,bead_num,ms_im,ms_om))
			return vals,ind
		vals,_ = jax.lax.scan(plot_loop,vals,jnp.arange(500))
		plt.imshow(vals,extent = (-30,30,-30,30))
		plt.colorbar()
		plt.show()		
		
	#We define a smooth value indicating if a bead is in the membrane
	@jax.jit
	def sibj(self,x,grad,mem_structure):
		bd1 = sj(x-mem_structure[0],grad)
		bd2 = (1.0-sj(x-mem_structure[7],grad))*bd1
		return bd2
		

	
	#A function to calculate the potential of a bead at a given z position
	#This is done by calculating the potential of each free direction
	#Vectorised over directions: padded (zero) directions are masked out rather than skipped with a cond
	@jax.jit
	def calc_pot_at_z_jit(self,z,zdist,ball,bead_type,curv,mem_structure_im,mem_structure_om):
		plmi = jnp.sign(curv)
		smoothness = 2
		#NOTE: indexed by direction, as in the original scan (self.surf_b_vals[ind] with ind over ball)
		b_vals = self.p_dir_bvals[:ball.shape[0]]
		circ_pos = ball+z
		dmsj_v = jax.vmap(self.dmsj,in_axes=(0,None,None,None,None,None))
		def zero_curv():
			cenz1 = 1e6
			cenz2 = -1e6
			cen1 = jnp.array([0.0,0.0,cenz1])
			cen2 = jnp.array([0.0,0.0,cenz2])
			zpos1 = -(jnp.linalg.norm(circ_pos-cen1,axis=1)-jnp.abs(cenz1))
			zpos2 = jnp.linalg.norm(circ_pos-cen2,axis=1)-jnp.abs(cenz2)
			tot_pot1 = b_vals*dmsj_v(zpos1,zdist,smoothness,bead_type,mem_structure_im,mem_structure_om)
			tot_pot2 = b_vals*dmsj_v(zpos2,zdist,smoothness,bead_type,mem_structure_im,mem_structure_om)
			return ((tot_pot2-tot_pot1)/2e-6)*curv+(tot_pot1+tot_pot2)/2
		def nzero_curv():
			cenz = -1.0/(curv+plmi*1e-9)
			cen = jnp.array([0.0,0.0,cenz])
			zpos = jnp.sign(curv)*(jnp.linalg.norm(circ_pos-cen,axis=1)-jnp.abs(cenz))
			return b_vals*dmsj_v(zpos,zdist,smoothness,bead_type,mem_structure_im,mem_structure_om)
		adj_tot_pot = jax.lax.cond(jnp.abs(curv) < 1e-6,zero_curv,nzero_curv)
		used = jnp.linalg.norm(ball,axis=1) >= 1e-5
		tot_pot = jnp.sum(jnp.where(used,adj_tot_pot,0.0))
		return tot_pot/(jnp.sum(used)+1e-5)
		
	#This is another function to polt the potential but for differing curvatures
	def show_pfield(self,bead_type,curv):
		xx = jnp.linspace(-41,39,100)
		zz = jnp.linspace(-40,40,100)
		cgrid = jnp.zeros((100,100))
		def spf1(cgrid,ind):
			ind2 = ind
			def spf2(cgrid,ind):
				grid_pos = jnp.array([xx[ind],0,zz[ind2]])
				cgrid = cgrid.at[ind2,ind].set(self.calc_pot_at_z_jit(grid_pos,0,jnp.array([[1,0,0]]),bead_type,curv,self.mem_structure_im,self.mem_structure_om))
				return cgrid,ind
			cgrid, _ = jax.lax.scan(spf2,cgrid,jnp.arange(100))
			return cgrid,ind
		cgrid,_ = jax.lax.scan(spf1,cgrid,jnp.arange(100))
		plt.imshow(cgrid)
		plt.show()
		
		
	#This function calculates the potential of the PG layer for a bead at a z value
	@jax.jit
	def pg_pot_at_z(self,z,ball,bead_type):
		smoothness = 2
		tot_pot_count = jnp.zeros(2)
		def calc_pot_fun_1(tot_pot_count,ind):
			def pot_cond_0(tot_pot_count):
				return tot_pot_count
			def not_pot_cond_0(tot_pot_count):
				zpos = ball[ind,2]+z
				zpos_abs = jnp.abs(zpos)
				tot_pot_count = tot_pot_count.at[1].set(tot_pot_count[1]+1)
				tot_pot_count = tot_pot_count.at[0].set(tot_pot_count[0]+self.pg_pot(zpos,smoothness,bead_type))
				return tot_pot_count
			tot_pot_count = jax.lax.cond(jnp.linalg.norm(ball[ind]) < 1e-5,pot_cond_0,not_pot_cond_0,tot_pot_count)
			return tot_pot_count,ind
		tot_pot_count,_ = jax.lax.scan(calc_pot_fun_1,tot_pot_count,jnp.arange(ball.shape[0]))
		tot_pot = tot_pot_count[0]/(tot_pot_count[1]+1e-5)
		return tot_pot
	
	#This is a more accurate calculation of the electrostatic potential contribution. Currently not in use, as it may not be more accurate. Further
	#investigation is required to find the best method of calculating charge contributions.	
	@jax.jit
	def new_charge_diff(self,z,zdist,curv,bead_type,mem_structure_im,mem_structure_om,c_scal):
		charge_const = -92.64 #This is hard coded; calculate such that units line up with parameters from Martini
		charge_const_im = charge_const*(self.charge_mult*c_scal)*self.Charge_B_mins[bead_type]
		charge_const_om = charge_const*(self.charge_mult_om*c_scal)*self.Charge_B_mins[bead_type]
		tot_charge = 0
		zpos = z+zdist
		grid_ex = 11
		grid_nums = 50
		cut_width = 0.01
		dx = jnp.pi*grid_ex*grid_ex/grid_nums

		def in_charge(x,msa,msb):
			return x
		def not_in_charge(x,msa,msb):
			def above(x,msa,msb):
				retval = msa
				return retval
			def below(x,msa,msb):
				retval = msb
				return retval
			retval = jax.lax.cond(x>msa,above,below,x,msa,msb)
			return retval
		zposa = jax.lax.cond((zpos<mem_structure_im[7])*(zpos>mem_structure_im[0]),in_charge,not_in_charge,zpos,mem_structure_im[7],mem_structure_im[0])
		charge_val = 0
		
		def zero_curv():
			return create_disk_grid_charg(grid_nums,grid_ex)
		def nzero_curv():
			orad = (1/(jnp.abs(curv)+1e-9))+zposa
			end_ang = jnp.arcsin(grid_ex/orad)/jnp.pi
			grid = create_sph_grid_charg(grid_nums,end_ang,orad)
			return grid
		grid = jax.lax.cond(jnp.abs(curv)< 1e-6,zero_curv,nzero_curv)	
		def calc_charge_fun(tot_charge,ind):
			imb = 1e-5
			zpos = z+tot_charge[2]
			point_a = jnp.array([0.0,0.0,zpos])
			point_b = jnp.array([grid[ind,0],grid[ind,1],grid[ind,2]+tot_charge[1]+1e-5])
			dist = jnp.linalg.norm(point_a-point_b)
			def not_cutoff(tot_charge):
				def lfive(tot_charge):
					tot_charge = tot_charge.at[0].set(tot_charge[0]+dx*((tot_charge[3]+tot_charge[1]*imb)/5.0))
					return tot_charge
				def gfive(tot_charge):
					tot_charge = tot_charge.at[0].set(tot_charge[0]+shifted_cos_cutoff(dist-grid_ex+cut_width,cut_width)*dx*((tot_charge[3]+tot_charge[1]*imb)/(jnp.abs(dist))))
					return tot_charge
				tot_charge = jax.lax.cond(dist < 5.0, lfive,gfive,tot_charge)
				return tot_charge
			def cutoff(tot_charge):
				return tot_charge
			tot_charge = jax.lax.cond(dist > grid_ex,cutoff,not_cutoff,tot_charge)
			return tot_charge,ind
		retval,_=jax.lax.scan(calc_charge_fun,jnp.array([0,zposa,zdist,charge_const_im-1e-5]),jnp.arange(grid_nums))
		#retvalb,_=jax.lax.scan(calc_charge_fun,jnp.array([0,zposb,zdist,charge_const_im]),jnp.arange(grid_nums))
		charge_val = retval[0]#+retvalb[0]
		def zero(charge_val):
			return charge_val
		def not_zero(charge_val):
			zpos = z-zdist
			zposa = jax.lax.cond((zpos<mem_structure_om[7])*(zpos>mem_structure_om[0]),in_charge,not_in_charge,zpos,mem_structure_om[7],mem_structure_om[0])
			retvalc,_=jax.lax.scan(calc_charge_fun,jnp.array([0,zposa,-zdist,charge_const_om-1e-5]),jnp.arange(grid_nums))
			
			charge_val += retvalc[0]# + retvald[0]
			
			return charge_val
		charge_val = jax.lax.cond(not self.dbmem,zero,not_zero,charge_val)
		return charge_val
	#This is the currently in use charge function. As noted before this may not be the most accurate and further investigation is required.
	#Vectorised over the charge grid; per-point branches are jnp.where (with a safe divisor so unselected branches stay finite)
	@jax.jit
	def new_charge(self,z,zdist,curv,bead_type,mem_structure_im,mem_structure_om,c_scal):
		charge_const = -92.64 #This is hard coded; calculate such that units line up with parameters from Martini
		charge_const_im = charge_const*(self.charge_mult)*self.Charge_B_mins[bead_type]
		charge_const_om = charge_const*(self.charge_mult_om)*self.Charge_B_mins[bead_type]
		zpos = z+zdist
		grid_ex = 11
		grid_nums = 50
		dx = jnp.pi*grid_ex*grid_ex/grid_nums
		def clamp(x,msa,msb):
			return jnp.where((x<msa)*(x>msb),x,jnp.where(x>msa,msa,msb))
		zposa = clamp(zpos,mem_structure_im[3],mem_structure_im[0])
		zposb = clamp(zpos,mem_structure_im[7],mem_structure_im[4])
		
		def zero_curv():
			return create_disk_grid_charg(grid_nums,grid_ex),1.0
		def nzero_curva():
			orad = (1/(jnp.abs(curv)+1e-9))+jnp.sign(curv)*zposa
			toobig = jnp.min(jnp.array([1,grid_ex/orad]))
			#1-sqrt(1-x^2) written as x^2/(1+sqrt(1-x^2)) so it doesn't cancel to 0 for flat membranes in 32-bit floats
			end_ang = (grid_nums+0.5)*(1+jnp.sqrt(1-toobig*toobig))/(toobig*toobig)
			
			
			#1-cos(arccos(1-a)) is just a
			area_c = 2*jnp.pi*orad*orad*(grid_nums+0.5)/end_ang
			area_mult = area_c/(jnp.pi*grid_ex*grid_ex)
			grid = jnp.sign(curv)*create_sph_grid_charg(grid_nums,end_ang,orad)
			return grid,area_mult
		def nzero_curvb():
			orad = (1/(jnp.abs(curv)+1e-9))+jnp.sign(curv)*zposb
			toobig = jnp.min(jnp.array([1,grid_ex/orad]))
			#1-sqrt(1-x^2) written as x^2/(1+sqrt(1-x^2)) so it doesn't cancel to 0 for flat membranes in 32-bit floats
			end_ang = (grid_nums+0.5)*(1+jnp.sqrt(1-toobig*toobig))/(toobig*toobig)
			#1-cos(arccos(1-a)) is just a
			area_c = 2*jnp.pi*orad*orad*(grid_nums+0.5)/end_ang
			area_mult = area_c/(jnp.pi*grid_ex*grid_ex)
			
			grid = jnp.sign(curv)*create_sph_grid_charg(grid_nums,end_ang,orad)
			return grid,area_mult
		grid_a,aream_a = jax.lax.cond(jnp.abs(curv)< 1e-6,zero_curv,nzero_curva)
		grid_b,aream_b = jax.lax.cond(jnp.abs(curv)< 1e-6,zero_curv,nzero_curvb)
		acmin = c_scal*1e-2*self.Charge_B_mins[bead_type]
		bcmin = 0
		#Sum over grid points of the charge sheet: zero beyond grid_ex, flat inside 5 A
		def calc_charge(grid,grid_z,z_shift,q):
			diff = jnp.stack([-grid[:,0],-grid[:,1],(z+z_shift)-(grid[:,2]+grid_z+1e-5)],axis=1)
			dist = jnp.linalg.norm(diff,axis=1)
			safe_dist = jnp.where(dist < 5,5.0,dist)
			inner = jnp.where(dist < 5,dx*(q/5.0-q/grid_ex),dx*(q/jnp.abs(safe_dist)-q/grid_ex))
			return jnp.sum(jnp.where(dist > grid_ex,0.0,inner))
		charge_val = calc_charge(grid_a,zposa,zdist,charge_const_im-acmin)*aream_a+calc_charge(grid_b,zposb,zdist,charge_const_im-bcmin)*aream_b
		if self.dbmem:
			zpos = z-zdist
			grid_temp = create_disk_grid_charg(grid_nums,grid_ex)
			zposa = clamp(zpos,mem_structure_om[3],mem_structure_om[0])
			zposb = clamp(zpos,mem_structure_om[7],mem_structure_om[4])
			charge_val += calc_charge(grid_temp,zposa,-zdist,charge_const_om-acmin) + calc_charge(grid_temp,zposb,-zdist,charge_const_om-bcmin)
		return charge_val
		
	#As above but for the PG layer
	@jax.jit
	def pg_charge_fun(self,z,bead_type):
		charge_const = -92.64
		charge_const = charge_const*(self.pg_charge)*self.Charge_B_mins[bead_type]
		tot_charge = 0
		zpos = z
		grid_ex = 11
		grid_nums = 50
		dx = jnp.pi*grid_ex*grid_ex/grid_nums
		grid = 	create_disk_grid(grid_nums,grid_ex)
		def in_charge(x,msa,msb):
			return x
		def not_in_charge(x,msa,msb):
			def above(x,msa,msb):
				retval = msa
				return retval
			def below(x,msa,msb):
				retval = msb
				return retval
			retval = jax.lax.cond(x>msa,above,below,x,msa,msb)
			return retval
		zposa = jax.lax.cond((zpos<self.pg_thickness/2)*(zpos>-self.pg_thickness/2),in_charge,not_in_charge,zpos,self.pg_thickness/2,-self.pg_thickness/2)
		charge_val = 0
		def calc_charge_fun(tot_charge,ind):
			zpos = z+tot_charge[2]
			point_a = jnp.array([0.0,0.0,zpos])
			point_b = jnp.array([grid[ind,0]*jnp.cos(grid[ind,1]),grid[ind,0]*jnp.sin(grid[ind,1]),tot_charge[1]+1e-5])
			dist = jnp.linalg.norm(point_a-point_b)
			def not_cutoff(tot_charge):
				def lfive(tot_charge):
					tot_charge = tot_charge.at[0].set(tot_charge[0]+dx*(charge_const/5.0-charge_const/grid_ex))
					return tot_charge
				def gfive(tot_charge):
					tot_charge = tot_charge.at[0].set(tot_charge[0]+dx*(charge_const/(jnp.abs(dist))-charge_const/grid_ex))
					return tot_charge
				tot_charge = jax.lax.cond(dist < 5, lfive,gfive,tot_charge)
				return tot_charge
			def cutoff(tot_charge):
				return tot_charge
			tot_charge = jax.lax.cond(dist > grid_ex,cutoff,not_cutoff,tot_charge)
			return tot_charge,ind
		retval,_=jax.lax.scan(calc_charge_fun,jnp.array([0,zposa]),jnp.arange(5))
		charge_val = retval[0]
		return charge_val
			
					
	#Potential of every surface bead for a given position (charge + membrane terms), vectorised over beads
	def bead_pots(self,position,mem_structure_im,mem_structure_om,c_scal):
		zdist_temp = position[0]
		in_depth = position[1]
		ang1 = position[2:5]
		ang2 = position[5:7]
		curv = position[7]/10
		plmi = jnp.sign(curv)
		ang1 /= jnp.linalg.norm(ang1)
		zdist = jnp.abs(zdist_temp*jnp.dot(ang1,jnp.array([0.0,0.0,1.0])))
		#On the padded surface (set_padded_surface): padding beads have zero weight, so they contribute nothing
		tester_poses = position_pointv2_jit(in_depth,ang1,ang2,self.p_surface_poses)
		test_spheres = jax.vmap(position_pointv2_jit,in_axes=(None,None,None,0))(0,ang1,ang2,self.p_spheres)
		charge_v = jax.vmap(self.new_charge,in_axes=(0,None,None,0,None,None,None))
		def zero_curv():
			cenz1 = 1e6
			cenz2 = -1e6
			cen1 = jnp.array([0.0,0.0,cenz1])
			cen2 = jnp.array([0.0,0.0,cenz2])
			zpos1 = -(jnp.linalg.norm(tester_poses-cen1,axis=1)-jnp.abs(cenz1))
			zpos2 = jnp.linalg.norm(tester_poses-cen2,axis=1)-jnp.abs(cenz2)
			tot_pot1 = self.p_weights*charge_v(zpos1,zdist,-1e-6,self.p_bead_types,mem_structure_im,mem_structure_om,c_scal)
			tot_pot2 = self.p_weights*charge_v(zpos2,zdist,1e-6,self.p_bead_types,mem_structure_im,mem_structure_om,c_scal)
			return ((tot_pot2-tot_pot1)/2e-6)*curv+(tot_pot1+tot_pot2)/2
		def nzero_curv():
			cenz = -1.0/(curv+plmi*1e-9)
			cen = jnp.array([0.0,0.0,cenz])
			zpos = jnp.sign(curv)*(jnp.linalg.norm(tester_poses-cen,axis=1)-jnp.abs(cenz))
			return self.p_weights*charge_v(zpos,zdist,curv,self.p_bead_types,mem_structure_im,mem_structure_om,c_scal)
		charge_pot = jax.lax.cond(jnp.abs(curv) < 1e-6,zero_curv,nzero_curv)
		mem_pot = self.p_weights*jax.vmap(self.calc_pot_at_z_jit,in_axes=(0,None,0,0,None,None,None))(tester_poses,zdist,test_spheres,self.p_bead_types,curv,mem_structure_im,mem_structure_om)
		return charge_pot+mem_pot
		
	#The same for beads and free directions already in place, about a membrane with a curvature along x and one along y
	#(membrane_height). With the two equal it is bead_pots for that curvature. The charge of the head groups is summed
	#over a patch 11 A across, which is given the mean of the two curvatures
	def shape_pots(self,poses,spheres,curv_x,curv_y,c_scal):
		mem_im,mem_om = self.mem_structure_im,self.mem_structure_om
		mean_curv = (curv_x+curv_y)/2
		mean_curv = jnp.where(jnp.abs(mean_curv) < 2e-6,2e-6,mean_curv)
		charge_pot = jax.vmap(self.new_charge,in_axes=(0,None,None,0,None,None,None))(membrane_height(poses,curv_x,curv_y),0.0,mean_curv,self.p_bead_types,mem_im,mem_om,c_scal)
		b_vals = self.p_dir_bvals[:spheres.shape[1]]
		dmsj_v = jax.vmap(self.dmsj,in_axes=(0,None,None,None,None,None))
		def bead(pos,ball,bead_type):
			pots = b_vals*dmsj_v(membrane_height(ball+pos,curv_x,curv_y),0.0,2,bead_type,mem_im,mem_om)
			used = jnp.sum(ball*ball,axis=1) >= 1e-10
			return jnp.sum(jnp.where(used,pots,0.0))/(jnp.sum(used)+1e-5)
		return self.p_weights*(charge_pot+jax.vmap(bead)(poses,spheres,self.p_bead_types))
	
	#Potential for a fit of the membrane's shape. fit holds the change from the pose rot: small turns about x, y and z
	#(in units of 0.1 rad), the depth (10 A) and the curvatures along x and y (0.01 1/A)
	def shape_pot(self,fit,rot,poses,spheres):
		turn = rotation_of(0.1*fit[:3])@rot
		poses = poses@turn.T-jnp.array([0.0,0.0,10.0])*fit[3]
		return jnp.sum(self.shape_pots(poses,spheres@turn.T,0.01*fit[4],0.01*fit[5],1))

	@jax.jit
	def shape_pot_grad(self,fit,rot):
		return jax.value_and_grad(self.shape_pot)(fit,rot,self.p_surface_poses,self.p_spheres)
	
	@partial(jax.pmap,in_axes=(None,0,0))
	def shape_pot_p(self,fits,rots):
		return jax.lax.map(lambda x: self.shape_pot(x[0],x[1],self.p_surface_poses,self.p_spheres),(fits,rots))

	#Potentials for many shapes and poses, shared between the devices
	def shape_pot_many(self,fits,rots):
		fits,rots = np.asarray(fits,dtype=float),np.asarray(rots,dtype=float)
		each = 32
		size = no_cpu*each
		pots = []
		for i in range(0,len(fits),size):
			f,r = fits[i:i+size],rots[i:i+size]
			fill = np.minimum(np.arange(size),len(f)-1)
			res = self.shape_pot_p(jnp.asarray(f[fill].reshape(no_cpu,each,6)),jnp.asarray(r[fill].reshape(no_cpu,each,3,3)))
			pots.append(np.asarray(res).reshape(-1)[:len(f)])
		return np.concatenate(pots)

	#The nearest minimum of the potential for a kind of shape ("flat", "sphere" or "two" curvatures), from a start.
	#Returns the potential and the fit
	def shape_minimum(self,fit,rot,kind,tilt=True):
		free = [3]+([0,1] if tilt else [])+([2] if kind == "two" else [])
		fit = np.array(fit,dtype=float)
		def full(p):
			f = fit.copy()
			f[free] = p[:len(free)]
			f[4:] = 0.0 if kind == "flat" else p[len(free):]
			return f
		def fun(p):
			pot,grad = self.shape_pot_grad(jnp.asarray(full(p)),jnp.asarray(rot))
			grad = np.nan_to_num(np.asarray(grad,dtype=float))
			curv = {"flat":[],"sphere":[grad[4]+grad[5]],"two":grad[4:]}[kind]
			return float(pot),np.concatenate([grad[free],curv])
		curv = {"flat":[],"sphere":[np.mean(fit[4:])],"two":fit[4:]}[kind]
		start = np.concatenate([fit[free],np.clip(curv,-100*MAX_CURVATURE,100*MAX_CURVATURE)])
		#Within 30 A and 45 degrees of the start, so that a fit stays in its own well
		bounds = [(v-(3 if n == 3 else 8),v+(3 if n == 3 else 8)) for n,v in zip(free,fit[free])]+[(-100*MAX_CURVATURE,100*MAX_CURVATURE)]*len(curv)
		res = scipy_minimize(fun,start,jac=True,method="L-BFGS-B",bounds=bounds,options={"maxiter":100,"ftol":1e-7})
		return float(res.fun),full(res.x)

	#Potential against depth for a pose and shape: the depths, the potentials and how deep the well at the pose is, the
	#lower of the barriers on its two sides (as approx_minima_depth has it)
	def shape_well(self,fit,rot):
		turn = np.asarray(rotation_of(jnp.asarray(0.1*fit[:3])))@rot
		z = (np.asarray(self.p_surface_poses)[:self.n_surf]@turn.T)[:,2]
		reach = self.memt_tails/2+20
		depths = np.sort(np.append(np.linspace(z.min()-reach,z.max()+reach,150),10*fit[3]))
		at = int(np.argmin(np.abs(depths-10*fit[3])))
		fits = np.repeat(np.concatenate([np.zeros(4),fit[4:]])[None],len(depths),axis=0)
		fits[:,3] = depths/10
		pots = self.shape_pot_many(fits,np.repeat(turn[None],len(depths),axis=0))
		return depths,pots,min(np.max(pots[:at+1]),np.max(pots[at:]))-pots[at]

	#The membrane's shape (-c). Every start of the main search is flat, and a curved membrane's best pose need not be near a
	#flat one's. So the potential is mapped over tilt, depth and curvature (a sphere's), the deepest wells are fitted, and
	#flat, sphere and two curvatures are compared in the best of them. The starting tilts are spread over the sphere, with
	#the main search's minima and, if the protein has one, its symmetry axis.
	#Symmetry says what the shape can be. About an axis along the normal with three or more subunits no direction in the
	#membrane differs from another, so both curvatures are the same: a sphere (or flat). A twofold axis allows any two.
	#shape is auto, sphere or two. auto takes the simplest shape that nothing more complex beats by a clear margin
	def fit_shapes(self,shape,orient_dir,axis=None,order=None):
		lean = self.lean()
		points = np.asarray(self.p_surface_poses)[:self.n_surf]
		reach = self.memt_tails/2+20
		up = np.array([0.0,0.0,1.0])
		axes = []
		if(axis is not None):
			axes.append(np.asarray(axis,dtype=float))
		if(self.symmetry_constraint):
			axes = [up]
		else:
			n = int(np.asarray(self.minima).shape[0]//5)
			for m in np.asarray(self.minima)[:min(n,8)]:
				axes.append(np.asarray(position_point_jit(0,m[2],m[3],jnp.eye(3))).T[2])
			i = np.arange(36)+0.5
			z = i/36
			ang = np.pi*(1+np.sqrt(5))*i
			axes += list(np.stack([np.sqrt(1-z*z)*np.cos(ang),np.sqrt(1-z*z)*np.sin(ang),z],axis=1))
		rots = [turn_to_z(a) for a in axes]
		#A protein can be shut inside a small sphere without being in the membrane at all: it then has a deep well, as any way
		#out crosses the membrane. So a curved membrane has to be spanned, with beads in its core and past it on both sides
		beads = np.asarray(self.all_poses)
		def spans(fit,rot):
			turn = np.asarray(rotation_of(jnp.asarray(0.1*np.asarray(fit[:3],dtype=float))))@rot
			poses = beads@turn.T-np.array([0,0,10*fit[3]])
			h = np.asarray(membrane_height(poses,0.01*fit[4],0.01*fit[5]))
			return np.sum(np.abs(h) < 10) >= 20 and np.sum(h > 14) >= 10 and np.sum(h < -14) >= 10
		#The positions in the membrane along each axis, for each curvature
		def wells_of(curvs):
			fits,turns,where,wells = [],[],[],[]
			for i,rot in enumerate(rots):
				z = points@rot[2]
				depths = np.arange(z.min()-reach,z.max()+reach+4,4.0)
				for c in curvs:
					where.append((i,c,len(fits),len(depths)))
					fits += [[0,0,0,d/10,c,c] for d in depths]
					turns += [rot]*len(depths)
			pots = lean.shape_pot_many(fits,turns)
			for i,c,start,num in where:
				p = pots[start:start+num]
				for j in range(1,num-1):
					if(p[j] <= p[j-1] and p[j] < p[j+1]):
						wells.append((min(np.max(p[:j+1]),np.max(p[j:]))-p[j],p[j],i,c,fits[start+j][3]))
			return [w for w in wells if w[3] == 0 or spans([0,0,0,w[4],w[3],w[3]],rots[w[2]])]
		
		top = 0.0
		#The value MemPrO re-ranks its minima by: deep wells first, then low potentials
		value = lambda well,pot: (0.8*min(well,DEEP_WELL)+top)**2+(min(pot,top)-top)**2
		tilt = not self.symmetry_constraint
		
		def fitted(fit,rot,kind):
			pot,fit = lean.shape_minimum(fit,rot,kind,tilt)
			turn = np.asarray(rotation_of(jnp.asarray(0.1*fit[:3])))@rot
			well = lean.shape_well(fit,rot)
			if(np.any(fit[4:] != 0) and not spans(fit,rot)):
				well = well[:2]+(0.0,)
			return {"kind":kind,"pot":pot,"fit":np.concatenate([np.zeros(3),fit[3:]]),"rot":turn,"well":well}
		
		def best(kind,starts,number):
			#Always from the poses with the symmetry axis along the normal too
			starts = starts[:number]+([w for w in starts[number:] if w[2] == 0][:2] if axis is not None else [])
			found = sorted([fitted([0,0,0,w[4],w[3],w[3]],rots[w[2]],kind) for w in starts],key=lambda s: -value(s["well"][2],s["pot"]))
			if(axis is None):
				return found
			#A symmetric protein sits with its axis along the normal or, for a twofold, in the membrane: other poses only count
			#if none of these is in the membrane
			right = [keeps(s) and s["well"][2] > 0 and spans(s["fit"],s["rot"]) for s in found]
			return [s for s,r in zip(found,right) if r]+[s for s,r in zip(found,right) if not r]
		score = lambda s: 0.8*min(s["well"][2],DEEP_WELL)-s["pot"]
		off = None
		if(axis is not None):
			off = lambda s: float(np.degrees(np.arccos(min(1.0,abs(np.dot(s["rot"]@np.asarray(axis),up))))))
			#A symmetric protein's axis is along the normal or, for a twofold (an antiparallel dimer), in the membrane. A flat
			#pose that tilts it puts one subunit in the membrane and leaves another out, as happens where the subunits are
			#at an angle to each other. It does not stand against a curved pose that keeps the symmetry and is no worse
			keeps = lambda s: off(s) < 15 or (order == 2 and off(s) > 75)
		
		#A protein that sits well in a flat membrane needs no curved one: its potential there is clearly below 0, it crosses the
		#membrane and its symmetry axis is where it should be. Only the others are fitted with curved membranes
		spheres,flats,sphere,two = [],[],None,None
		equal = order is not None and order > 2
		settled = False
		if(shape == "auto"):
			wells = wells_of([0.0])
			if(len(wells) != 0):
				top = max(w[1] for w in wells)
				wells.sort(key=lambda w: -value(w[0],w[1]))
				flats = best("flat",wells,5)
				flat = flats[0]
				settled = flat["pot"] < FLAT_POTENTIAL and spans(flat["fit"],flat["rot"]) and (axis is None or keeps(flat))
		if(not settled):
			wells = wells_of(np.arange(-3,4)*0.4)
			if(len(wells) == 0):
				raise SystemExit("ERROR: -c found no position of the protein in a membrane.")
			top = max(w[1] for w in wells)
			wells.sort(key=lambda w: -value(w[0],w[1]))
			spheres = best("sphere",wells,8)
			flats = best("flat",[w for w in wells if w[3] == 0],5)
			sphere = spheres[0]
		
			#A flat membrane in the sphere's own pose too, as its best pose elsewhere may be another way round
			here = fitted(sphere["fit"]*np.array([1,1,1,1,0,0]),sphere["rot"],"flat")
			flat = max([flats[0],here],key=lambda s: value(s["well"][2],s["pot"])) if len(flats) != 0 else here
		
			if(axis is not None):
				if(keeps(sphere) and not keeps(flat) and score(sphere) > score(flat)):
					flat = here
			equal = order is not None and order > 2 and off(sphere) < 10
			two = None
			if(shape == "two" or (shape == "auto" and not equal)):
				starts,turns = [],[]
				for s in (sphere,flat):
					c = np.mean(s["fit"][4:])
					pairs = [(2*c,0),(1.5*c,0.5*c),(1.25*c,0.75*c),(c,0)] if abs(c) > 0.1 else [(0.6,0),(-0.6,0),(0.5,-0.5)]
					for ang in np.arange(8)*np.pi/8:
						turn = np.asarray(rotation_of(jnp.array([0.0,0.0,ang])))@s["rot"]
						for a,b in pairs:
							for d in (-0.6,0.0,0.6):
								starts.append([0,0,0,s["fit"][3]+d,a,b])
								turns.append(turn)
				order_of = np.argsort(lean.shape_pot_many(starts,turns))[:6]
				two = max((fitted(starts[j],turns[j],"two") for j in order_of),key=lambda s: value(s["well"][2],s["pot"]))
				#The stronger curvature is along x
				if(abs(two["fit"][5]) > abs(two["fit"][4])):
					two["rot"] = np.array([[0.0,1.0,0.0],[-1.0,0.0,0.0],[0.0,0.0,1.0]])@two["rot"]
					two["fit"][4:] = two["fit"][4:][::-1]
		
		#Both have to improve: the well of a protein with a large soluble domain deepens in any small sphere, as the domain
		#would have to cross the membrane to leave. A fit that ends at the tightest curvature allowed is not one
		better = lambda a,b: b["pot"]-a["pot"]+np.clip(0.8*(a["well"][2]-b["well"][2]),-WELL_GAIN,WELL_GAIN) > SHAPE_MARGIN and b["pot"]-a["pot"] > POTENTIAL_MARGIN and np.max(np.abs(a["fit"][4:])) < 98*MAX_CURVATURE
		if(settled):
			chosen = flat
		elif(shape == "sphere"):
			chosen = sphere
		elif(shape == "two"):
			chosen = two
		else:
			chosen = sphere if better(sphere,flat) else flat
			if(two is not None and better(two,chosen)):
				chosen = two
		self.shapes = {"flat":flat,"sphere":sphere,"two":two,"chosen":chosen}
		
		words = {"flat":"flat","sphere":"sphere","two":"two curvatures"}
		note = words[chosen["kind"]]+" (-cs "+shape+"). Potential and well depth: "
		note += ", ".join(words[k]+" %.1f and %.1f"%(s["pot"],s["well"][2]) for k,s in (("flat",flat),("sphere",sphere),("two",two)) if s is not None)
		if(axis is None):
			note += ". No symmetry axis found"
		else:
			note += ". C%d axis %.0f degrees from the membrane normal"%(order,off(chosen))
			if(equal and shape == "auto" and not settled):
				note += ", so the curvature is the same in every direction"
		if(settled):
			note += ". No curved membrane was tried, as the protein crosses the flat one with a potential below %.0f"%FLAT_POTENTIAL
		self.shape_note = note
		print("Membrane shape: "+note)
		
		#The ranks: the chosen one, then the other wells the fits found in another pose
		ranks = [chosen]
		for s in sorted(spheres+flats,key=lambda s: -value(s["well"][2],s["pot"])):
			if(all(abs(np.dot(s["rot"][2],r["rot"][2])) < np.cos(np.pi/12) or abs(abs(s["fit"][3])-abs(r["fit"][3])) > 1.0 for r in ranks) and s["well"][2] > 0):
				ranks.append(s)
		n = len(ranks)
		minima = np.zeros((5*n,4))
		self.rank_turns,self.rank_shapes = [],[]
		for i,s in enumerate(ranks):
			#The angles MemPrO keeps, which bring the direction in the protein that is along the normal onto z
			#(position_point); the rest of the pose is a turn about z
			zdir = s["rot"][2]
			minima[i] = [0,10*s["fit"][3],np.arctan2(zdir[0],zdir[1])%(2*np.pi),np.arccos(np.clip(zdir[2],-1,1))]
			kept = np.asarray(position_point_jit(0,minima[i,2],minima[i,3],jnp.eye(3))).T
			self.rank_turns.append(s["rot"]@kept.T)
			self.rank_shapes.append(0.01*s["fit"][4:])
			minima[n+i] = 1+sum(1 for w in wells if abs(np.dot(rots[w[2]][2],zdir)) > np.cos(np.pi/12))
			minima[2*n+i] = s["pot"]
			minima[4*n+i] = 10*np.mean(self.rank_shapes[-1])
		self.minima = jnp.asarray(minima)
		self.no_mins = n
		self.minima_ind = jnp.arange(n)
		self.new_memt_im = jnp.zeros(n)+self.memt_tails
		self.new_memt_om = jnp.zeros(n)+self.memt_tails_om
		self.re_rank_pots = np.array([s["pot"] for s in ranks])
		self.re_rank_disses = np.array([s["well"][2] for s in ranks])
		self.re_rank_vals = np.array([value(s["well"][2],s["pot"]) for s in ranks])
		
		for i,s in enumerate(ranks):
			rank_dir = orient_dir+"Rank_"+str(i+1)+"/"
			os.makedirs(rank_dir,exist_ok=True)
			if not getattr(self,"make_plots",True):
				continue
			curv = np.linspace(-MAX_CURVATURE,MAX_CURVATURE,60)
			fits = np.array([[0,0,0,s["fit"][3],100*c,100*c] for c in curv])
			for x,y,label,title,name in ((s["well"][0],s["well"][1],"Z","z position relative to centre of membrane","Z_potential_curve"),
					(curv,lean.shape_pot_many(fits,np.repeat(s["rot"][None],60,axis=0)),"Curvature (1/A)","curvature (sphere)","curv_potential_curve")):
				plt.plot(x,y)
				plt.ylabel("Potential energy")
				plt.xlabel(label)
				plt.title("Potential energy against "+title)
				plt.tight_layout()
				plt.savefig(rank_dir+name+".png")
				plt.clf()

	#A function that calculates if a protein is fully ejected from the membrane
	@jax.jit
	def calc_in_water_jit(self,position,tol,mem_structure_im,mem_structure_om):
		return jnp.sum(self.bead_pots(position,mem_structure_im,mem_structure_om,1))<tol


	#A function that calculates the potential of the protein for a given position
	#@jax.jit
	def calc_pot_jit(self,position,mem_structure_im,mem_structure_om,c_scal):
		curv = position[7]/10
		tot_pot = jnp.sum(self.bead_pots(position,mem_structure_im,mem_structure_om,c_scal))
		return tot_pot + 10000*jnp.abs(curv)*sj(jnp.abs(curv)-0.02,10000)
		
		
		
	#This function calculates the potential as a vector of each bead's contribution. This is used when writing this information to a PDB file.
	#It is particularially useful when trying to understand why certain orientations are not working.
	@jax.jit
	def calc_pot_per_bead(self,position,mem_structure_im,mem_structure_om):
		return 100.0*self.bead_pots(position,mem_structure_im,mem_structure_om,1)
		
	#Function to calculate the potential of the PG layer at a given z
	@jax.jit			
	def calc_pot_pg(self,position,pg_z,mem_structure_im,mem_structure_om):
		charge_const = -92.64
		zdist_temp = position[0]
		in_depth = position[1]
		ang1 = position[2:5]
		ang2 = position[5:7]
		ang1 /= jnp.linalg.norm(ang1)
		zdist = jnp.abs(zdist_temp*jnp.dot(ang1,jnp.array([0.0,0.0,1.0])))
		tester_poses = position_pointv2_jit(in_depth,ang1,ang2,self.p_surface_poses)
		def rot_spheres(carry,ind):
			new_spheres = position_pointv2_jit(0,ang1,ang2,self.p_spheres[ind])
			return carry,new_spheres
		_,test_spheres = jax.lax.scan(rot_spheres,0,jnp.arange(self.p_spheres.shape[0]))
		tot_pot = 0
		def calc_pot_fun_1(tot_pot,ind):
			tot_pot += self.p_weights[ind]*self.pg_pot_at_z(tester_poses[ind,2]+pg_z,test_spheres[ind],self.p_bead_types[ind])
			tot_pot += self.p_weights[ind]*self.pg_charge_fun(tester_poses[ind,2]+pg_z,self.p_bead_types[ind])
			return tot_pot,ind
		tot_pot,_ = jax.lax.scan(calc_pot_fun_1,tot_pot,jnp.arange(tester_poses.shape[0]))
		tot_pot += potential_between_sheets(zdist-pg_z+mem_structure_om[0]-self.pg_thickness/2,10,20,-self.sheet_charge*charge_const)+potential_between_sheets(zdist+pg_z+mem_structure_im[0]-self.pg_thickness/2,10,20,-self.sheet_charge*charge_const)
		return tot_pot
		

	#Differentiating the potential to get gradients for minimisation
	@jax.jit
	def pot_grad(self,position,c_scal):
		return jax.grad(self.calc_pot_jit,argnums=0)(position,self.mem_structure_im,self.mem_structure_om,c_scal)



	#The following functions are involved in finding the hydrphobic core of the protein
	def get_hydro_core_v3(self):
		surface_count = self.surface_poses.shape[0]
		sposes = self.surface_poses
		hydro_val = jnp.array(self.W_B_mins)
		hydro_index = jnp.array(jax.device_get(self.bead_types),dtype=int)
		
		
		@jax.vmap
		def gch1(ind):
			ind_fix = ind
			mens = jnp.zeros(surface_count+1)
			def gch2(mens,ind):
				def in_r(mens):
					vnd = jnp.array(mens[-1],dtype = int)
					mens = mens.at[vnd].set(hydro_val[hydro_index[ind]])
					mens = mens.at[-1].set(mens[-1] + 1)
					return mens
				def nin_r(mens):
					return mens
				mens = jax.lax.cond(jnp.linalg.norm(sposes[ind]-sposes[ind_fix]) < 20,in_r,nin_r,mens)
				return mens,ind
			mens,_ = jax.lax.scan(gch2,mens,jnp.arange(surface_count))
			vnd = jnp.array(mens[-1],dtype = int)
			nnh = jnp.sum(mens[:-1])/vnd
			return nnh
		nnh = gch1(jnp.arange(surface_count))
		cut = jnp.percentile(nnh,98)
		core = jnp.mean(sposes[nnh>=cut],axis=0)
		return core
		
	def get_hydro_core_v3_p1(self,zdir,xydir):
		sposes = position_pointv2_jit(0,zdir,xydir,self.surface_poses)
		surface_count = self.surface_poses.shape[0]
		hydro_val = jnp.array(self.W_B_mins)
		hydro_index = jnp.array(jax.device_get(self.bead_types),dtype=int)
		
		@jax.vmap
		def gch1(ind):
			ind_fix = ind
			mens = jnp.zeros(surface_count+1)
			def gch2(mens,ind):
				def in_r(mens):
					vnd = jnp.array(mens[-1],dtype = int)
					mens = mens.at[vnd].set(hydro_val[hydro_index[ind]])
					mens = mens.at[-1].set(mens[-1] + 1)
					return mens
				def nin_r(mens):
					return mens
				mens = jax.lax.cond(jnp.linalg.norm(sposes[ind]-sposes[ind_fix]) < 20,in_r,nin_r,mens)
				return mens,ind
			mens,_ = jax.lax.scan(gch2,mens,jnp.arange(surface_count))
			vnd = jnp.array(mens[-1],dtype = int)
			nnh = jnp.sum(mens[:-1])/vnd
			return nnh
		nnh = gch1(jnp.arange(surface_count))
		cut = jnp.percentile(nnh,98)
		core = jnp.mean(sposes[nnh>=cut],axis=0)
		return core
	
	#A function that takes a weighted mean of points to try and get a good starting guess for insertion depth
	@jax.jit
	def get_hydrophobic_core_jit(self):
		hydro_cut_off = -3
		hydro_range = 10
		av_pos_count = jnp.zeros(4)
		def hydro_fun_1(carry,ind):
			av_countp = 0
			def is_hydro_1(av_countp):
				def hydro_fun2(ind_fix,ind):
					def is_close(av_countpp):
						def is_hydro_2(av_countpp):
							av_countpp += 1
							return av_countpp
						def not_hydro_2(av_countpp):
							return av_countpp
						av_countpp = jax.lax.cond(self.surf_b_vals[ind]*self.W_B_mins[self.bead_types[ind]] > hydro_cut_off,is_hydro_2,not_hydro_2,av_countpp)
						return av_countpp
					def not_close(av_countpp):
						return av_countpp
					ind_fix = ind_fix.at[1].set(jax.lax.cond(jnp.linalg.norm(self.surface_poses[ind]-self.surface_poses[ind_fix[0]]) < hydro_range,is_close,not_close,ind_fix[1]))
					return ind_fix,ind
				out,_ = jax.lax.scan(hydro_fun2,jnp.array([ind,av_countp]),jnp.arange(self.surface_poses.shape[0]))
				av_countp = out[1]
				return av_countp
			def not_hydro_1(av_countp):				
				return av_countp
			av_countp = jax.lax.cond(self.surf_b_vals[ind]*self.W_B_mins[self.bead_types[ind]] > hydro_cut_off,is_hydro_1,not_hydro_1,av_countp)
			return carry,av_countp
		_,all_count = jax.lax.scan(hydro_fun_1,0,jnp.arange(self.surface_poses.shape[0]))
		lower_bound = jnp.max(all_count)*0.9
		
		def hydro_fun_3(av_pos_count,ind):
			def is_dens(av_pos_count):
				av_pos_count = av_pos_count.at[3].set(av_pos_count[3]+all_count[ind]*all_count[ind])
				av_pos_count = av_pos_count.at[:3].set(av_pos_count[:3]+all_count[ind]*all_count[ind]*self.surface_poses[ind])
				return av_pos_count
			def is_not_dens(av_pos_count):
				return av_pos_count
			av_pos_count = jax.lax.cond(all_count[ind] >=lower_bound,is_dens,is_not_dens,av_pos_count)
			return av_pos_count,ind
		av_pos_count,_ = jax.lax.scan(hydro_fun_3,av_pos_count,jnp.arange(self.surface_poses.shape[0]))
		return av_pos_count[:3]/av_pos_count[3]
		

	#An improved version of the above
	def hydro_core_imp(self,surface_poses,bead_types):
		num_binsx = jnp.array(jnp.floor(jnp.max(jnp.abs(surface_poses[:,0]))/10),dtype=int)
		num_binsy = jnp.array(jnp.floor(jnp.max(jnp.abs(surface_poses[:,1]))/10),dtype=int)
		num_binsz = jnp.array(jnp.floor(jnp.max(jnp.abs(surface_poses[:,2]))/10),dtype=int)
		rangerx = jnp.max(surface_poses[:,0])
		rangery = jnp.max(surface_poses[:,1])
		rangerz = jnp.max(surface_poses[:,2])
		x = jnp.linspace(-rangerx,rangerx,num_binsx)
		y = jnp.linspace(-rangery,rangery,num_binsy)
		z = jnp.linspace(-rangerz,rangerz,num_binsz)
		xm,ym,zm = jnp.meshgrid(x,y,z)
		ys = jnp.zeros((num_binsx,num_binsy,num_binsz,2))
		def hydro_fingerprint_fun(ys,ind):
			xpos = surface_poses[ind][0]
			ypos = surface_poses[ind][1]
			zpos = surface_poses[ind][2]
			hydro_val =self.W_B_mins[bead_types[ind]]
			x_ind = jnp.array(num_binsx*(xpos+rangerx)/(rangerx*2),dtype=int)
			y_ind = jnp.array(num_binsy*(ypos+rangery)/(rangery*2),dtype=int)
			z_ind = jnp.array(num_binsz*(zpos+rangerz)/(rangerz*2),dtype=int)
			ys = ys.at[x_ind,y_ind,z_ind,0].set(ys[x_ind,y_ind,z_ind,0]+hydro_val)
			ys = ys.at[x_ind,y_ind,z_ind,1].set(ys[x_ind,y_ind,z_ind,1]+1)
			return ys,ind
		ys,_ = jax.lax.scan(hydro_fingerprint_fun,ys,jnp.arange(surface_poses.shape[0]))
		y_vals = ys[:,:,:,0]/(ys[:,:,:,1]+1e-5)
		y_vals = y_vals.ravel()
		xmf = xm.ravel()
		ymf = ym.ravel()
		zmf = zm.ravel()
		def hydro_norm(y_vals,ind):
			def zero(y_vals):
				y_vals = y_vals.at[ind].set(-8)
				return y_vals
			def not_zero(y_vals):
				return y_vals
			y_vals = jax.lax.cond(y_vals[ind] == 0,zero,not_zero,y_vals)
			return y_vals,ind
		y_vals,_ = jax.lax.scan(hydro_norm,y_vals,jnp.arange(y_vals.shape[0]))
		is_hydro = xmf[y_vals>-3].size
		hydro_core = jnp.zeros(3)
		hydro_corex = jnp.mean(xmf[y_vals>-3])
		hydro_corey = jnp.mean(ymf[y_vals>-3])
		hydro_corez = jnp.mean(zmf[y_vals>-3])
		def empty():
			return jnp.mean(surface_poses,axis=0)
		def not_empty():
			return jnp.array([hydro_corex,hydro_corey,hydro_corez])
		hydro_core = jax.lax.cond(is_hydro == 0,empty,not_empty)
		return hydro_core
		
	#A simple function to find the extend of the protein in certain configuration
	def get_extent(self,position):
		zdist_temp = position[0]
		in_depth = position[1]
		ang1 = position[2:5]
		ang2 = position[5:7]
		ang1 /= jnp.linalg.norm(ang1)
		zdist = jnp.abs(zdist_temp*jnp.dot(ang1,jnp.array([0.0,0.0,1.0])))
		#Padding beads are copies of a real bead, so the extent is the same as for the unpadded surface
		tester_poses = position_pointv2_jit(in_depth,ang1,ang2,self.p_surface_poses)
		return jnp.min(tester_poses[:,0]),jnp.max(tester_poses[:,0]),jnp.min(tester_poses[:,1]),jnp.max(tester_poses[:,1]),jnp.min(tester_poses[:,2]),jnp.max(tester_poses[:,2])

	#A function to finds the minimal insertion depth (within range) via grid search
	#This is in general expensive but is good for peripheral proteins
	def z_pot(self,max_iter,ranger,zdir,xydir,shift = 0):
		zs = jnp.linspace(-ranger+shift,ranger+shift,max_iter)#20
		pots = jnp.zeros(max_iter)
		def calc_pot_fun(pots,ind):
			posi = jnp.zeros(8)
			posi = posi.at[1].set(zs[ind])
			posi = posi.at[2:5].set(zdir)
			posi = posi.at[5:7].set(xydir)
			posi = posi.at[7].set(0)
			pots = pots.at[ind].set(self.calc_pot_jit(posi,self.mem_structure_im,self.mem_structure_om,0))
			return pots,ind
		pots,_ = jax.lax.scan(calc_pot_fun,pots,jnp.arange(max_iter))
		best_ind = jnp.argmin(pots)
		return zs[best_ind]
	
	#A series of function for getting potential curves while varying certain variables
	def z_pot_for_ps(self,max_iter,ranger,zdir,xydir,mem_structure,shift = 0):
		zs = jnp.linspace(-ranger+shift,ranger+shift,max_iter)
		pots = jnp.zeros(max_iter)
		def calc_pot_fun(pots,ind):
			posi = jnp.zeros(8)
			posi = posi.at[1].set(zs[ind])
			posi = posi.at[2:5].set(zdir)
			posi = posi.at[5:7].set(xydir)
			posi = posi.at[7].set(0)
			pots = pots.at[ind].set(self.calc_pot_jit(posi,mem_structure,mem_structure,0))
			return pots,ind
		pots,_ = jax.lax.scan(calc_pot_fun,pots,jnp.arange(max_iter))
		best_ind = jnp.argmin(pots)
		return zs[best_ind]
		
	def z_pot_no_range(self,max_iter,zdir,xydir):
		posi = jnp.zeros(8)
		posi = posi.at[2:5].set(zdir)
		posi = posi.at[5:7].set(xydir)
		posi = posi.at[7].set(0)
		_,_,_,_,mini,maxi = self.get_extent(posi)
		zs = jnp.linspace(mini-(self.memt_tails/2-10),maxi+(self.memt_tails/2-10),max_iter)#20 TODO Want it to sink into membrane a little more probably but need to go so test later <------------------------------------------------------------------
		def calc_pot_fun(posi,ind):
			posi = posi.at[1].set(zs[ind])
			reter = self.calc_pot_jit(posi,self.mem_structure_im,self.mem_structure_om,0)
			return posi,reter
		_,pots = jax.lax.scan(calc_pot_fun,posi,jnp.arange(max_iter))
		best_ind = jnp.argmin(pots)
		return zs[best_ind]
		
		
	#The same as above but it plots the potential (for debugging purposes)
	def z_pot_plot(self,max_iter,ranger,zdir,xydir):
		posi = jnp.zeros(8)
		posi = posi.at[2:5].set(zdir)
		posi = posi.at[5:7].set(xydir)
		posi = posi.at[7].set(0)
		_,_,_,_,mini,maxi = self.get_extent(posi)
		rang_min = mini-(self.memt_tails/2+20)
		rang_max = maxi+(self.memt_tails/2+20)
		zs = jnp.linspace(rang_min,rang_max,max_iter)		
		pots = jnp.zeros(max_iter)
		def calc_pot_fun(pots,ind):
			posi = jnp.zeros(0)
			posi = posi.at[1].set(zs[ind])
			posi = posi.at[2:5].set(zdir)
			posi = posi.at[5:7].set(xydir)
			posi = posi.at[7].set(0)
			pots = pots.at[ind].set(self.calc_pot_jit(posi,self.mem_structure_im,self.mem_structure_om,0))
			return pots,ind
		pots,_ = jax.lax.scan(calc_pot_fun,pots,jnp.arange(max_iter))
		best_ind = jnp.argmin(pots)
		plt.plot(zs,pots)
		plt.ylabel("Potential energy")
		plt.xlabel("Z")
		plt.title("Potential energy against z position relative to center of membrane")
		plt.tight_layout()
		plt.show()
		
	@partial(jax.jit,static_argnums=1)
	def c_pot_plot(self,max_iter,zdir,xydir,zss):
		posi = jnp.zeros(8)
		posi = posi.at[1].set(zss)
		posi = posi.at[2:5].set(zdir)
		posi = posi.at[5:7].set(xydir)
		posi = posi.at[7].set(0)
		cs = jnp.linspace(-0.18,0.18,max_iter)		
		pots = jnp.zeros(max_iter)
		def calc_pot_fun(pots,ind):
			posi = jnp.zeros(8)
			posi = posi.at[1].set(zss)
			posi = posi.at[2:5].set(zdir)
			posi = posi.at[5:7].set(xydir)
			posi = posi.at[7].set(cs[ind])
			pots = pots.at[ind].set(self.calc_pot_jit(posi,self.mem_structure_im,self.mem_structure_om,0))
			return pots,ind
		pots,_ = jax.lax.scan(calc_pot_fun,pots,jnp.arange(max_iter))
		best_ind = jnp.argmin(pots)
		return pots,cs
		
	def ang_pot_plot(self,max_iter,ranger,zdir,xydir):
		zs = jnp.linspace(-jnp.pi,jnp.pi,max_iter)		
		pots = jnp.zeros(max_iter)
		def calc_pot_fun(pots,ind):
			rot_mat = jnp.array([[jnp.cos(zs[ind]),0,-jnp.sin(zs[ind])],[0,1,0],[jnp.sin(zs[ind]),0,jnp.cos(zs[ind])]])
			posi = jnp.zeros(7)
			posi = posi.at[1].set(-10)
			posi = posi.at[2:5].set(jnp.dot(rot_mat,zdir))
			posi = posi.at[5:7].set(xydir)
			pots = pots.at[ind].set(self.calc_pot_jit(posi,self.mem_structure_im,self.mem_structure_om,0))
			return pots,ind
		pots,_ = jax.lax.scan(calc_pot_fun,pots,jnp.arange(max_iter))
		best_ind = jnp.argmin(pots)
		plt.plot(zs,pots)
		plt.ylabel("Potential energy")
		plt.xlabel("Radians")
		plt.title("Potential energy against angle")
		plt.tight_layout()
		plt.show()
		
		
	#This is same as above but does not plot. This is for minima testing
	@partial(jax.jit,static_argnums=1)
	def z_pot_graph(self,max_iter,ranger,zdir,xydir,in_depth,curv):
		
		posi = jnp.zeros(8)
		posi = posi.at[2:5].set(zdir)
		posi = posi.at[5:7].set(xydir)
		posi = posi.at[7].set(curv)
		_,_,_,_,mini,maxi = self.get_extent(posi)
		rang_min = mini-(self.memt_tails/2+20)
		rang_max = maxi+(self.memt_tails/2+20)
		zs = jnp.linspace(rang_min,rang_max,max_iter)
		in_depth_ind = ((in_depth-rang_min)/(rang_max-rang_min))*max_iter
		in_depth_ind = jnp.array(in_depth_ind,dtype=int) 
		pots = jnp.zeros(max_iter)
		def calc_pot_fun(pots,ind):
			posi = jnp.zeros(8)
			posi = posi.at[1].set(zs[ind])
			posi = posi.at[2:5].set(zdir)
			posi = posi.at[5:7].set(xydir)
			posi = posi.at[7].set(curv)
			pots = pots.at[ind].set(self.calc_pot_jit(posi,self.mem_structure_im,self.mem_structure_om,0))
			return pots,ind
		pots,_ = jax.lax.scan(calc_pot_fun,pots,jnp.arange(max_iter))
			
		return pots,zs,in_depth_ind

	
	#This function plots the PG layer potential surface(curve)
	def pg_pot_plot(self,nums,min_ind,mem_structure_im,mem_structure_om):
		if(self.curva):
			mins = np.array(self.minima_c)
		else:
			mins = np.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		ranger = jnp.abs(min_poses[min_ind][0]*jnp.cos(min_poses[min_ind][3]))
		xs = jnp.linspace(-ranger-self.mem_structure[0]+self.pg_thickness/2,ranger+self.mem_structure[0]-self.pg_thickness/2,nums)
		start_zdir = position_point_jit(0,min_poses[min_ind][2],min_poses[min_ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
		start_xydir =  position_point_jit(0,min_poses[min_ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
		test_pos = jnp.concatenate([jnp.array([min_poses[min_ind][0],min_poses[min_ind][1]]),start_zdir,start_xydir])
		ys = [self.calc_pot_pg(test_pos,z,mem_structure_im,mem_structure_om) for z in xs]
		plt.plot(xs,ys)
		bot,top = plt.ylim()
		plt.ylim(0,3000)
		plt.show()
	
	#This function evaluates the position of the PG layer 
	def get_pg_pos(self,nums,min_ind,mem_structure_im,mem_structure_om,pg_guess):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		ranger = jnp.abs(min_poses[min_ind][0]*jnp.cos(min_poses[min_ind][3]))
		xs = jnp.linspace(-ranger-self.mem_structure[0]+self.pg_thickness/2,ranger+self.mem_structure[0]-self.pg_thickness/2,nums)
		pguess = jnp.zeros(xs.shape[0])
		def is_pgguess(pguess):
			xval = xs-(-ranger-self.mem_structure[0]+pg_guess)
			def pgloop(pguess,ind):
				pguess = pguess.at[ind].set(1.5*((0.2*xval[ind]*xval[ind]-50))*sj(-xval[ind]*xval[ind],0.03))
				return pguess,ind
			pguess,_ = jax.lax.scan(pgloop,pguess,jnp.arange(xs.shape[0]))		
			return pguess
		def isn_pgguess(pguess):
			return pguess
		pguess = jax.lax.cond(pg_guess > 0,is_pgguess,isn_pgguess,pguess)
			
				
		start_zdir = position_point_jit(0,min_poses[min_ind][2],min_poses[min_ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
		start_xydir =  position_point_jit(0,min_poses[min_ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
		test_pos = jnp.concatenate([jnp.array([min_poses[min_ind][0],min_poses[min_ind][1]]),start_zdir,start_xydir])
		ps = jnp.zeros(nums)
		def pg_pot_fun(ps,ind):
			ps = ps.at[ind].set(self.calc_pot_pg(test_pos,xs[ind],mem_structure_im,mem_structure_om))
			return ps, ind
		ps,_ = jax.lax.scan(pg_pot_fun,ps,jnp.arange(nums))
		return ps+pguess,xs
	

	#A good starting point for periplasmic spanning proteins is very important
	#This is as the potential energy landscape in the z direction has many minima
	#The current method used certainly biases the final position
	#However for these proteins the starting positions is known to be close already
	#Overall not much additional work is needed if the starting z pos is good.

	#A function that uses the hydrophobic core functions to determine a good starting periplasmic space width
	def calc_start_for_ps(self):
		hydro_core =  self.hydro_core_imp(self.surface_poses,self.bead_types)
		surface_poses = self.surface_poses - hydro_core
		bead_pos = self.bead_types[surface_poses[:,2]>0]
		bead_neg = self.bead_types[surface_poses[:,2]<0]
		surface_poses_pos = surface_poses[surface_poses[:,2]>0]
		surface_poses_neg = surface_poses[surface_poses[:,2]<0]
		
		pos_core = self.hydro_core_imp(surface_poses_pos,bead_pos)
		neg_core = self.hydro_core_imp(surface_poses_neg,bead_neg)
		zdist = (pos_core-neg_core)[2]/2
		start_z = (pos_core+neg_core)[2]/2
		return zdist,start_z
		
		 
	#A function that uses the z potemtail scanning functions to determine a good starting periplasmic space width
	def calc_start_for_ps_imp(self):
		maxz = jnp.max(self.surface_poses[:,2])+20
		minz = jnp.min(self.surface_poses[:,2])-20
		half_mem = self.memt_total/2.0
		rplus = jnp.abs(maxz/2)-half_mem
		rminus = jnp.abs(minz/2)-half_mem
		rangplus = rplus-rplus/4
		shiftplus = maxz/2+rplus/4
		rangminus = rminus-rminus/4
		shiftminus = minz/2-rminus/4
		charge_im_temp = self.charge_mult
		self.charge_mult =self.charge_mult_om
		zplus = self.z_pot_for_ps(100,rangplus,jnp.array([0,0,1]),jnp.array([1,0]),self.mem_structure_om,shift = shiftplus)
		self.charge_mult= charge_im_temp
		zminus = self.z_pot_for_ps(100,rangminus,jnp.array([0,0,1]),jnp.array([1,0]),self.mem_structure_im,shift = shiftminus)
		
		zdist = (zplus-zminus)/2
		start_z = (zplus+zminus)/2
		return zdist,start_z
		
	#A function the minimises potential from a given starting position
	def minimise(self,starting_pos,max_iter):	
		pot = 0
		data = jnp.zeros(25)
		num = 8
		gamma = jnp.array([self.gamma_val]*num,)
		ep = 1e-8
		tol = 1e-10
		data = data.at[:num].set(starting_pos[:num])
		descent = 0.0
		curv_descent = 0.0
		def zero(descent):
			return descent
		def not_zero(descent):
			descent = 1.0
			return descent
		descent = jax.lax.cond(not self.dbmem,zero,not_zero,descent)
		curv_descent = jax.lax.cond(not self.gcurv,zero,not_zero,curv_descent)
		data = data.at[num-1].set(0)
		data = data.at[num*2:num*3].set(jnp.array([self.lr_pos]*num))#???
		data = data.at[num*2+num-1].set(data[num*2+num-1]/100000)
		data = data.at[num*3].set(1)

		def min_fun_1(data,ind):
			grad = jnp.zeros(num)
			timeser = 0			
			def go_g(grad):
				grad = jnp.array(self.pot_grad(data[:num],timeser))
				return grad
			def stop_g(grad):
				return grad
			grad = jax.lax.cond(data[num*3] > 0.5,go_g,stop_g,grad)
	
			def isnanj():
				return 1
			def isnnanj():
				return 0
			def close(data):
				data = data.at[num*3].set(0)
				return data
			def far(data):
				data = data.at[num*3].set(1)
				return data
			data = jax.lax.cond(jnp.linalg.norm(grad)<tol,close,far,data)	
			data = data.at[num:num*2].set(data[num:num*2]*gamma + (1-gamma)*grad*grad)
			

			rms_grad = jnp.sqrt(ep + data[num:num*2])
			rms_change = jnp.sqrt(ep+data[num*2:num*3])
			change = -(rms_change/rms_grad)*grad
			change = change.at[0].set(change[0]*descent)
			change = change.at[num-1].set(change[num-1]*curv_descent)
			if self.symmetry_constraint:
				change = change.at[2:5].set(0)
			
			
			data = data.at[:num].set(data[:num]+change)
			diff_data = jnp.array([data[0],-data[1],data[2],jnp.pi+data[3]])
			data = data.at[num*2:num*3].set(gamma*data[num*2:num*3]+(1-gamma)*change*change)
			return data,ind
		final_data,_ = jax.lax.scan(min_fun_1,data,jnp.arange(max_iter))
	
		final_pot = self.calc_pot_jit(final_data[:num],self.mem_structure_im,self.mem_structure_om,1)
		flipped_data = final_data.copy()
		
		#There were issue flipping the protein so a very explicit method is used (can be replaced to be something that is cleaner)
		normed = jnp.array([flipped_data[5],flipped_data[6],0.0])
		normed2 = jnp.array([flipped_data[2],flipped_data[3],flipped_data[4]])
		
		normed2 /= jnp.linalg.norm(normed2)
		
		direc1 = jnp.cross(normed2,jnp.array([0.0,0.0,1.0]))
		ang1 = rot_ep*jnp.dot(normed2,jnp.array([0.0,0.0,1.0]))
		
		rot1qi = jnp.array([ang1+1,direc1[0],direc1[1],direc1[2]])
		rot1qi /= jnp.linalg.norm(rot1qi)
		rot1q = qcong_jit(rot1qi)

		
		xydir_cor = jnp.array([flipped_data[5],flipped_data[6],0.0])
		xydir_cor /= jnp.linalg.norm(xydir_cor)
		
		rotated_zdir = position_point_jit(0.0,0.0,jnp.pi,jnp.array([normed2]))[0]
		xycqp = jnp.array([0.0,xydir_cor[0],xydir_cor[1],xydir_cor[2]])
		xycrot_qp = qmul_jit(rot1q,qmul_jit(xycqp,rot1qi))
		xycrot_p = xycrot_qp[1:]
		
		rotated_xydir = position_point_jit(0.0,0.0,jnp.pi,jnp.array([xycrot_p]))[0]
		
		direc1 = jnp.cross(rotated_zdir,jnp.array([0.0,0.0,1.0]))
		ang1 = rot_ep*jnp.dot(rotated_zdir,jnp.array([0.0,0.0,1.0]))
		
		rot1q = jnp.array([ang1+1,direc1[0],direc1[1],direc1[2]])
		rot1q /= jnp.linalg.norm(rot1q)
		rot1qi = qcong_jit(rot1q)
		
		xycqp = jnp.array([0.0,rotated_xydir[0],rotated_xydir[1],rotated_xydir[2]])
		xycrot_qp = qmul_jit(rot1q,qmul_jit(xycqp,rot1qi))
		xycrot_p = xycrot_qp[1:]

		flipped_data = flipped_data.at[2:5].set(rotated_zdir)
		flipped_data = flipped_data.at[5:7].set(xycrot_p[:2])
		flipped_data = flipped_data.at[7].set(-flipped_data[7])
		flipped_data = flipped_data.at[1].set(-flipped_data[1])
		#With -dm a fit stays the way up it started: the starts cover both. (The protein was turned over and the two membranes
		#swapped, which is the same arrangement upside down, so rounding decided, and a barrel already in the outer membrane
		#could end up in the inner one. Nor can the potential be asked: a pump's helices and barrel fit 24 and 28 A alike)
		if self.dbmem:
			final_flipped = jnp.inf
		else:
			final_flipped = self.calc_pot_jit(flipped_data[:num],self.mem_structure_im,self.mem_structure_om,1)
		def flip(final_data):
			return flipped_data
		def no_flip(final_data):
			return final_data
		final_data = jax.lax.cond(final_pot > final_flipped,flip,no_flip,final_data)
		final_pot_pos = jnp.zeros(num+1)
		final_pot_pos = final_pot_pos.at[:num].set(final_data[:num])
		final_pot_pos = final_pot_pos.at[num].set(self.calc_pot_jit(final_data[:num],self.mem_structure_im,self.mem_structure_om,0))
		return final_pot_pos
				
	#We turn minimise into a parallelised method
	@partial(jax.jit,static_argnums=2)
	def minimise_p(self,starting_pos,max_iter):
		if use_gpu:
			#Each GPU minimises its share of the configurations together (rows are split evenly across GPUs)
			per_dev = starting_pos.reshape(no_cpu,-1,starting_pos.shape[-1])
			res = jax.pmap(jax.vmap(self.minimise,in_axes=(0,None)),static_broadcasted_argnums=1,in_axes=(0,None))(per_dev,max_iter)
			return res.reshape(starting_pos.shape[0],-1)
		return jax.pmap(self.minimise,static_broadcasted_argnums=1,in_axes=(0,None))(starting_pos,max_iter)
		

	# Calculating the hydrophobic core for each starting configuration	
	#Equivalent to get_hydro_core_v3_p1 for every starting direction: the neighbour hydrophobicity only depends on
	#distances between beads, which rotation doesn't change, so the core is found once and then rotated
	def get_starts(self,angs):
		return self.lean().get_starts_p(jnp.asarray(angs))

	#On the padded surface: padding beads are left out of the neighbourhoods, the percentile and the core
	@jax.jit
	def get_starts_p(self,angs):
		sposes = self.p_surface_poses
		valid = self.p_valid
		hydro_val = self.W_B_mins[self.p_bead_types]
		def neighbour_hydro(p):
			in_r = (jnp.linalg.norm(sposes-p,axis=-1) < 20)*valid
			return jnp.sum(in_r*hydro_val)/jnp.sum(in_r)
		nnh = jax.lax.map(neighbour_hydro,sposes,batch_size=256)
		cut = jnp.nanpercentile(jnp.where(valid,nnh,jnp.nan),98)
		in_core = (nnh>=cut)*valid
		core = jnp.sum(jnp.where(in_core[:,None],sposes,0.0),axis=0)/jnp.sum(in_core)
		if self.symmetry_constraint:
			start_zdirs = jnp.tile(jnp.array([0.0,0.0,1.0]),(angs.shape[0],1))
		else:
			start_zdirs = jax.vmap(lambda a: position_point_jit(0,a[1],a[0],jnp.array([[0.0,0.0,1.0]]))[0])(angs)
		start_xydirs = jax.vmap(lambda a: position_point_jit(0,a[1],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2])(angs)
		return jax.vmap(lambda zdir,xydir: position_pointv2(0,zdir,xydir,core[None])[0])(start_zdirs,start_xydirs)
		
	#The starting configurations: one per direction in angs, at the insertion depth from start_z (or, for peripheral
	#proteins, the best depth from a scan). Jitted with the protein as an input so it compiles once per padded size;
	#peri and dbmem are fixed settings, so the branch not taken is not traced
	@partial(jax.jit,static_argnums=1)
	def start_configurations(self,grid_size,start_z,zdist,angs):
		pos_grid = jnp.zeros((grid_size,9))
		def min_plot_fun_1(pos_grid,ind):
			if self.symmetry_constraint:
				start_zdir = jnp.array([0.0,0.0,1.0])
			else:
				start_zdir = position_point_jit(0,angs[ind][1],angs[ind][0],jnp.array([[0.0,0.0,1.0]]))[0]
			start_xydir =  position_point_jit(0,angs[ind][1],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
			#Using a different starting insertion depth for peripheral proteins
			if self.peri:
				new_start_z = self.z_pot_no_range(100,start_zdir,start_xydir)
			elif self.dbmem:
				new_start_z = position_point_jit(0,angs[ind][1],angs[ind][0],jnp.array([start_z[0]]))[0,2]
			else:
				new_start_z = start_z[ind,2]
			pos = jnp.concatenate([jnp.array([zdist,new_start_z]),start_zdir,start_xydir,jnp.zeros(1),jnp.zeros(1)])
			pos_grid = pos_grid.at[ind].set(pos)
			return pos_grid,ind
		pos_grid,_ = jax.lax.scan(min_plot_fun_1,pos_grid,jnp.arange(grid_size))
		return pos_grid

	#A function that minimises on a set of different starting positions. This is important as there can be local minima
	#placed: for each of the first starts, the depth and half the separation of the membranes (-dm, segment_starts)
	def minimise_on_grid(self,grid_size,start_z,zdist,angs,max_iter,placed=()):
		lean = self.lean()
		
		#One configuration per CPU device per batch, or every configuration in a single batch on GPU
		batch_size = no_cpu*int(np.ceil(grid_size/no_cpu)) if use_gpu else no_cpu
		no_runs = int(np.ceil(grid_size/batch_size))
		
		pos_grid = lean.start_configurations(grid_size,jnp.asarray(start_z),jnp.asarray(zdist,dtype=jnp.asarray(angs).dtype),jnp.asarray(angs))
		if len(placed) > 0:
			pos_grid = pos_grid.at[:len(placed),:2].set(jnp.asarray(np.asarray(placed)[:,::-1],dtype=pos_grid.dtype))
		self.start_grid = pos_grid.copy()
		no_grid = pos_grid.shape[0]
		pos_grid =jnp.pad(pos_grid,((0,no_runs*batch_size - no_grid),(0,0)),mode="edge")

		result_grid = jnp.zeros_like(pos_grid)
	
		print("Batch size:",batch_size,"(GPU)" if use_gpu else "")
		print("Number of batches:",no_runs)
		times_taken = jnp.zeros(no_runs)
		#This non-JAX for loop is needed because pmap doesn't interact well with scan
		for i in range(no_runs):
			timers = time.time()
			print("Starting batch",str(i+1)+"/"+str(no_runs))
			result_grid = result_grid.at[i::no_runs].set(lean.minimise_p(pos_grid[i::no_runs],max_iter))
			times_taken = times_taken.at[i].set((time.time()-timers))
			if(i > 5):
				time_rem = jnp.array((no_runs-(i+1))*jnp.mean(times_taken[i-5:i+1]),dtype=int)
			elif(i>1):
				time_rem = jnp.array((no_runs-(i+1))*jnp.mean(times_taken[1:i+1]),dtype=int)
			else:
				time_rem = jnp.array((no_runs-(i+1))*jnp.mean(times_taken[:i+1]),dtype=int)
		self.result_grid=result_grid[:no_grid]
		jax.block_until_ready(result_grid)
		
	#A function to normalise positions to allow comparisons
	def normalise_pos(self,position):
		new_pos = jnp.zeros(4)
		new_pos = new_pos.at[:2].set(position[:2])
		zdir_test_a = position[2:5]
		zdir_test_a /= jnp.linalg.norm(zdir_test_a)
		new_pos = new_pos.at[3].set(jnp.arccos(jnp.dot(zdir_test_a,jnp.array([0.0,0.0,1.0]))))
		xydir_test = jnp.array([position[5],position[6],0])
		zdir_test = jnp.array([position[2],position[3],0])
		anga = 0.0
		def z_dir_zero(anga,xydir_test,zdir_test):
			return 0.0
		def z_dir_not_zero(anga,xydir_test,zdir_test):
			xydir_test /= jnp.linalg.norm(xydir_test)
			zdir_test /= jnp.linalg.norm(zdir_test)
			anga = jnp.arctan2(jnp.dot(jnp.cross(zdir_test,xydir_test),jnp.array([0.0,0.0,1.0])),jnp.dot(xydir_test,zdir_test))
			return anga
		anga = jax.lax.cond(jnp.linalg.norm(zdir_test)<1e-5,z_dir_zero,z_dir_not_zero,anga,xydir_test,zdir_test)

		new_pos = new_pos.at[2].set(anga)
		
		def norm_fun_1(new_pos):
			new_pos = new_pos.at[3].set(new_pos[3]-2*jnp.pi)
			return new_pos
		def norm_cond_1(new_pos):
			return new_pos[3] > jnp.pi
		
		def norm_fun_2(new_pos):
			new_pos = new_pos.at[3].set(new_pos[3]+2*jnp.pi)
			return new_pos
		def norm_cond_2(new_pos):
			return new_pos[3] < -jnp.pi
			
		new_pos = jax.lax.while_loop(norm_cond_1,norm_fun_1,new_pos)
		new_pos = jax.lax.while_loop(norm_cond_2,norm_fun_2,new_pos)
		
		def is_neg(new_pos):
			new_pos = new_pos.at[3].set(-new_pos[3])
			new_pos = new_pos.at[2].set(new_pos[2]+jnp.pi)
			return new_pos
		def is_pos(new_pos):
			return new_pos
		new_pos = jax.lax.cond(new_pos[3]< 0,is_neg,is_pos,new_pos)
		
		def norm_fun_3(ang):
			ang += jnp.pi*2
			return ang
		def norm_cond_3(ang):
			return ang < 0
			
		def norm_fun_4(ang):
			ang -= jnp.pi*2
			return ang
		def norm_cond_4(ang):
			return ang > 2*jnp.pi
			
		new_pos = new_pos.at[2].set(jax.lax.while_loop(norm_cond_3,norm_fun_3,new_pos[2]))
		new_pos = new_pos.at[2].set(jax.lax.while_loop(norm_cond_4,norm_fun_4,new_pos[2]))
		
		def in_water(new_pos):
			new_pos = jnp.zeros_like(new_pos)
			new_pos = new_pos.at[1].set(-300)
			return new_pos
		def not_in_water(new_pos):
			return new_pos
		return new_pos

	#A function for calculating which positions are equivalent.
	#This will return all unique minima and there frequency
	def collect_minima_info(self,grid_size):
		pos_tracker = jnp.array([[0,0,1]],dtype="float64")
		results = jnp.reshape(self.result_grid,(grid_size,9))
		
		start_grid = jnp.reshape(self.start_grid,(grid_size,9))
		res_spos = jnp.zeros((grid_size,1,3))
		color_grid = jnp.zeros((grid_size,3),dtype="float64")
		pot_grid = self.result_grid[:,-1]
		sposs = jnp.zeros((grid_size,4))
		start_sposs = jnp.zeros((grid_size,4))
		def calc_spos(spos,ind):
			spos = spos.at[ind].set(self.normalise_pos(results[ind][:7]))
			return spos,ind
		sposs,_ = jax.lax.scan(calc_spos,sposs,jnp.arange(grid_size))
		
		
		osposs,_ = jax.lax.scan(calc_spos,sposs,jnp.arange(grid_size))
		
		def calc_spos(spos,ind):
			spos = spos.at[ind].set(self.normalise_pos(start_grid[ind][:7]))
			return spos,ind
		start_sposs,_ = jax.lax.scan(calc_spos,start_sposs,jnp.arange(grid_size))
		
		
		
		def calc_poses_fun_1(res_spos,ind):
			spos = sposs[ind]
			part_pos = position_point_jit(0,spos[2],spos[3],pos_tracker)
			res_spos = res_spos.at[ind].set(position_point_jit(0,-spos[2],0,part_pos))
			return res_spos,ind
			
		res_spos,_ = jax.lax.scan(calc_poses_fun_1,res_spos,jnp.arange(grid_size))
	
		#Collecting minima which are equivalent
		minima_types = jnp.zeros(grid_size+1,dtype = "int")
		dtol_a = jnp.pi/24.0
		dtol_z = 5
		dtol_p = 50
		ep = 1-1e-6
		#Two configurations are the same minimum if their direction, insertion depth and potential are all close.
		#Each configuration takes the type of the first configuration it matches (a new type if that is itself),
		#as the original nested scan did, but the pairwise tests are done all at once
		dirs = res_spos[:,0,:]
		ang_d = jnp.arccos(ep*jnp.sum(dirs[:,None,:]*dirs[None,:,:],axis=-1))
		z_d = jnp.abs(sposs[:,1][:,None]-sposs[:,1][None,:])
		p_d = jnp.abs(results[:,4][:,None]-results[:,4][None,:])
		same = (ang_d < dtol_a)*(z_d < dtol_z)*(p_d < dtol_p)
		first_match = jnp.where(jnp.any(same,axis=1),jnp.argmax(same,axis=1)+1,0)
		def calc_no_poses_fun_1(minima_types,ind):
			ind_type = first_match[ind]
			ind_type = jnp.where(ind_type-1 < ind,minima_types[ind_type-1],ind_type)
			is_big = ind_type > minima_types[-1]
			minima_types = minima_types.at[-1].add(jnp.array(is_big,dtype=int))
			ind_type = jnp.where(is_big,minima_types[-1],ind_type)
			minima_types = minima_types.at[ind].set(ind_type)
			return minima_types,ind
		minima_types,_= jax.lax.scan(calc_no_poses_fun_1,minima_types,jnp.arange(grid_size))
		
		
				
		
		
		
		min_res_spos = jnp.zeros((minima_types[-1],8))
		def av_min_res_spos(min_res_spos,ind):
			spos = sposs[ind]
			correct_positon = position_point_jit(0,spos[2],spos[3],jnp.array([[0,0,1]]))
			correct_positon = position_point_jit(0,-spos[2],0,correct_positon)[0]
			min_res_spos = min_res_spos.at[minima_types[ind]-1,:3].set(min_res_spos[minima_types[ind]-1,:3]+correct_positon)
			min_res_spos = min_res_spos.at[minima_types[ind]-1,3].set(min_res_spos[minima_types[ind]-1,3]+spos[1])
			min_res_spos = min_res_spos.at[minima_types[ind]-1,4:].set(min_res_spos[minima_types[ind]-1,4:]+1)
			return min_res_spos,ind
		min_res_spos,_ = jax.lax.scan(av_min_res_spos,min_res_spos,np.arange(grid_size))
		min_res_spos = min_res_spos.at[:,:4].set(min_res_spos[:,:4]/min_res_spos[:,4:])
		
		
		prev_sposes = jnp.zeros(minima_types[-1]+1)+10
		prev_sposes = prev_sposes.at[minima_types[-1]].set(2.0)
		def fix_spos(prev_sposes,ind):
			spos = sposs[ind].copy()
			index = jnp.array(prev_sposes[-1],dtype=int)
			def first(prev_sposes):
				prev_sposes = prev_sposes.at[minima_types[ind]-1].set(spos[index])
				return prev_sposes
			def nfirst(prev_sposes):
				return prev_sposes
			prev_sposes = jax.lax.cond(prev_sposes[minima_types[ind]-1] > 9,first,nfirst,prev_sposes)
			def far(spos):
				def below(spos):
					spos = spos.at[index].set(spos[index]+2*jnp.pi)
					return spos
				def above(spos):
					spos = spos.at[index].set(spos[index]-2*jnp.pi)
					return spos
				return jax.lax.cond(prev_sposes[minima_types[ind]-1]>spos[index],below,above,spos)
				
			def nfar(spos):
				return spos		
				
			spos = jax.lax.cond(jnp.abs(prev_sposes[minima_types[ind]-1]-spos[index])>jnp.pi/2,far,nfar,spos)
			return prev_sposes,spos[index]
		_,sposs_ind2 = jax.lax.scan(fix_spos,prev_sposes,jnp.arange(grid_size))
		prev_sposes = prev_sposes.at[minima_types[-1]].set(3.0)
		_,sposs_ind3 = jax.lax.scan(fix_spos,prev_sposes,jnp.arange(grid_size))
		sposs = sposs.at[:,2].set(sposs_ind2)
		sposs = sposs.at[:,3].set(sposs_ind3)
		
				
		minima = jnp.zeros(((minima_types[-1])*5,4))
		def av_minima_fun_1(minima,ind):
			spos = sposs[ind]
			minima = minima.at[minima_types[ind]-1].set(minima[minima_types[ind]-1]+spos[:4])
			minima = minima.at[minima_types[ind]-1+minima_types[-1]].set(minima[minima_types[ind]-1+minima_types[-1]]+1)
			minima = minima.at[minima_types[ind]-1+2*minima_types[-1]].set(minima[minima_types[ind]-1+2*minima_types[-1]]+results[ind][8])
			minima = minima.at[minima_types[ind]-1+3*minima_types[-1]].set(minima[minima_types[ind]-1+3*minima_types[-1]]+spos[0]*jnp.cos(spos[3]))
			minima = minima.at[minima_types[ind]-1+4*minima_types[-1]].set(minima[minima_types[ind]-1+4*minima_types[-1]]+results[ind][7])
			return minima, ind
		minima,_ = jax.lax.scan(av_minima_fun_1,minima,jnp.arange(minima_types.shape[0]-1))
		minima = minima.at[:minima_types[-1]].set(minima[:minima_types[-1]]/minima[minima_types[-1]:2*minima_types[-1]])
		minima = minima.at[2*minima_types[-1]:3*minima_types[-1]].set(minima[2*minima_types[-1]:3*minima_types[-1]]/minima[minima_types[-1]:2*minima_types[-1]])
		minima = minima.at[3*minima_types[-1]:4*minima_types[-1]].set(minima[3*minima_types[-1]:4*minima_types[-1]]/minima[minima_types[-1]:2*minima_types[-1]])
		minima = minima.at[4*minima_types[-1]:].set(minima[4*minima_types[-1]:]/minima[minima_types[-1]:2*minima_types[-1]])
		minima_ind = jnp.zeros(minima_types[-1])
		if self.rank_sort == "h":
			minima_ind = jnp.argsort(minima[minima_types[-1]:2*minima_types[-1],0])[::-1]
		elif self.rank_sort == "p":
			minima_ind = jnp.argsort(minima[2*minima_types[-1]:3*minima_types[-1],0])
		minima = minima.at[:minima_types[-1]].set(minima[minima_ind])
		minima = minima.at[minima_types[-1]:2*minima_types[-1]].set(minima[minima_ind+minima_types[-1]])
		minima = minima.at[2*minima_types[-1]:3*minima_types[-1]].set(minima[minima_ind+2*minima_types[-1]])
		minima = minima.at[3*minima_types[-1]:4*minima_types[-1]].set(minima[minima_ind+3*minima_types[-1]])
		minima = minima.at[4*minima_types[-1]:].set(minima[minima_ind+4*minima_types[-1]])
		devs = jnp.zeros(minima_types[-1])
		
		#Getting deviations from rank 1
		def get_min_devs(devs,ind):
			dev1 = jnp.arccos(jnp.dot(min_res_spos[minima_ind[ind+1],:3],min_res_spos[minima_ind[0],:3]))
			dev2 = jnp.abs(min_res_spos[minima_ind[ind+1],3]-min_res_spos[minima_ind[0],3])/100
			devs = devs.at[minima_ind[ind+1]].set(dev1+dev2)
			return devs,ind
		devs,_ = jax.lax.scan(get_min_devs,devs,jnp.arange(minima_types[-1]-1))
		
		#Getting color associated with the deviations
		def color_grid_fun_2(color_grid,ind):
			spos = sposs[ind]
			colr = 1.0
			colg = 1-devs[minima_types[ind]-1]/3
			colb = 1-devs[minima_types[ind]-1]/3

			def gone(col):
				col = 1.0
				return col
			def lone(col):
				return col
			
			def lzero(col):
				col=0.0
				return col
			def gzero(col):
				return col
				
			colr = jax.lax.cond(colr > 1, gone,lone,colr)
			colg = jax.lax.cond(colg > 1, gone,lone,colg)
			colb = jax.lax.cond(colb > 1, gone,lone,colb)
	 
			colr = jax.lax.cond(colr < 0, lzero,gzero,colr)
			colg = jax.lax.cond(colg < 0, lzero,gzero,colg)
			colb = jax.lax.cond(colb < 0, lzero,gzero,colb)
			color_grid = color_grid.at[ind].set(jnp.array([colr,colg,colb]))
			return color_grid,ind
			
		color_grid,_ = jax.lax.scan(color_grid_fun_2,color_grid,jnp.arange(color_grid.shape[0]))

		self.minima = jnp.array(minima)
		
		self.minima_types = minima_types[:-1]
		self.minima_ind = minima_ind
		self.no_mins = minima_types[-1]
		self.new_memt_im = jnp.zeros(minima_types[-1])+self.memt_tails
		self.new_memt_om = jnp.zeros(minima_types[-1])+self.memt_tails_om
		
		self.re_rank_vals = jnp.zeros(minima_types[-1])
		self.re_rank_pots = jnp.zeros(minima_types[-1])
		self.re_rank_disses = jnp.zeros(minima_types[-1])		
		
		return jnp.array(color_grid),pot_grid
		
	def re_rank_minima(self,orient_dir):
		nminima_ind = jnp.zeros(self.no_mins)
		nminima_ind = jnp.argsort(self.re_rank_vals)[::-1]
		
		self.minima = self.minima.at[:self.no_mins].set(self.minima[nminima_ind])
		self.minima = self.minima.at[self.no_mins:2*self.no_mins].set(self.minima[nminima_ind+self.no_mins])
		self.minima = self.minima.at[2*self.no_mins:3*self.no_mins].set(self.minima[nminima_ind+2*self.no_mins])
		self.minima = self.minima.at[3*self.no_mins:4*self.no_mins].set(self.minima[nminima_ind+3*self.no_mins])
		self.minima = self.minima.at[4*self.no_mins:].set(self.minima[nminima_ind+4*self.no_mins])
		

		nminima_ind = jnp.array(nminima_ind)
		self.re_rank_pots = jnp.array(self.re_rank_pots)[nminima_ind]
		self.re_rank_vals = jnp.array(self.re_rank_vals)[nminima_ind]
		self.re_rank_disses = jnp.array(self.re_rank_disses)[nminima_ind]	
		
		self.minima_ind = jnp.array(self.minima_ind)[nminima_ind] #TODO?
		
		if not getattr(self,"make_plots",True):
			return
		for i in range(self.no_mins):
			inder = np.where(nminima_ind == i)
			os.rename(orient_dir+"Rank_"+str(i+1)+"/Z_potential_curve.png",orient_dir+"Rank_"+str(i+1)+"/Z_potential_curve_"+str(inder[0][0]+1)+".png")
			os.rename(orient_dir+"Rank_"+str(i+1)+"/curv_potential_curve.png",orient_dir+"Rank_"+str(i+1)+"/curv_potential_curve_"+str(inder[0][0]+1)+".png")
			if(inder[0][0]+1 != i+1):
				shutil.move(orient_dir+"Rank_"+str(i+1)+"/Z_potential_curve_"+str(inder[0][0]+1)+".png",orient_dir+"Rank_"+str(inder[0][0]+1))
				shutil.move(orient_dir+"Rank_"+str(i+1)+"/curv_potential_curve_"+str(inder[0][0]+1)+".png",orient_dir+"Rank_"+str(inder[0][0]+1))
		for i in range(self.no_mins):	
			os.rename(orient_dir+"Rank_"+str(i+1)+"/Z_potential_curve_"+str(i+1)+".png",orient_dir+"Rank_"+str(i+1)+"/Z_potential_curve.png")
			os.rename(orient_dir+"Rank_"+str(i+1)+"/curv_potential_curve_"+str(i+1)+".png",orient_dir+"Rank_"+str(i+1)+"/curv_potential_curve.png")
	#This function optimises the membrane thickness (Should probably be JAXED)
	@partial(jax.jit,static_argnums=2)
	def optimise_mem_thickness(self,ind,fine,outer):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		min_hits = mins[no_mins:no_mins*2,0]
		min_hits = 100*min_hits/(np.sum(min_hits))
		min_pots = mins[no_mins*2:no_mins*3,0]
		min_zdist = jnp.abs(mins[no_mins*3:,0])
		min_curvs = mins[no_mins*4:,0]
		numa = self.numa
		numb = self.numb
		
		zdir = position_point_jit(0,min_poses[ind][2],min_poses[ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
		xydir =  position_point_jit(0,min_poses[ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
		position = jnp.concatenate([jnp.array([min_poses[ind][0],min_poses[ind][1]]),zdir,xydir,jnp.array([min_curvs[ind]])])
		
		
		insd_grid = jnp.linspace(-5,5,fine)
		def is_outer3():
			return self.memt_tails_om
		def is_inner3():
			return self.memt_tails
		memt_start = jax.lax.cond(outer,is_outer3,is_inner3)
		memt_grid = jnp.linspace(memt_start-20,memt_start+20,fine)
		vals = jnp.zeros((fine,fine))
		def memt_fun1(vals,ind):
			ind_fix = ind
			def memt_fun2(vals,ind):
				
				def zero(change):
					return change,0.0
				def not_zero(change):
					def is_outer2(change):
						return -change/2
					def is_inner2(change):
						return change/2
					return change/2,jax.lax.cond(outer,is_outer2,is_inner2,change)
				chg1,chg2 = jax.lax.cond(position[0] < 1e-5,zero,not_zero,insd_grid[ind])
				position_test = position.at[1].set(position[1]+chg1)
				position_test = position_test.at[0].set(position[0]+chg2)
				
				heads = self.memt_heads
				h1_w = heads/6.0
				h2_w = heads/6.0
				h3_w = heads/6.0
				
				l_w = memt_grid[ind_fix]
				meml = -l_w/2.0 -h1_w -h2_w-h3_w
				def is_outer(mem_structure_im,mem_structure_om):
					return jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w]),mem_structure_im.copy()
				def is_inner(mem_structure_im,mem_structure_om):
					return mem_structure_om.copy(),jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
				mem_structure_om,mem_structure_im = jax.lax.cond(outer,is_outer,is_inner,self.mem_structure_im,self.mem_structure_om)
				vals = vals.at[ind,ind_fix].set(self.calc_pot_jit(position_test,mem_structure_im,mem_structure_om,0))
				return vals, ind
			vals,_=jax.lax.scan(memt_fun2,vals,jnp.arange(fine))
			return vals,ind
		vals,_=jax.lax.scan(memt_fun1,vals,jnp.arange(fine))
		best = jnp.unravel_index(jnp.argmin(vals),(fine,fine))
		best_pos = insd_grid[best[0]]+position[1]
		best_memt = memt_grid[best[1]]
		return best_pos,best_memt
		
	#This function evaluates the optimal membrane thickness for all minima
	def optimise_memt_all(self):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_zdist = jnp.abs(mins[no_mins*3:,0])
		carry = jnp.zeros(5*no_mins)
		new_poses = jnp.zeros(no_mins)
		new_zdists = jnp.zeros(no_mins)
		min_poses = mins[:no_mins]
		
		def allmem_fun1(carry,ind):
			def zero(carry):
				bpos,bmem_im = self.optimise_mem_thickness(ind,10,False)
				carry = carry.at[ind].set(bpos)
				carry = carry.at[ind+no_mins*2].set(bmem_im)
				
				zdir = position_point_jit(0,min_poses[ind][2],min_poses[ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
				xydir =  position_point_jit(0,min_poses[ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
				position = jnp.concatenate([jnp.array([min_poses[ind][0],min_poses[ind][1]]),zdir,xydir])
				
				position_test = position.at[1].set(bpos)
				
				
				heads = self.memt_heads
				h1_w = heads/6.0
				h2_w = heads/6.0
				h3_w = heads/6.0
				
				l_w = bmem_im
				meml = -l_w/2.0 -h1_w -h2_w-h3_w
				mem_structure_im = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
					
				
				carry = carry.at[ind+no_mins*4].set(self.calc_pot_jit(position_test,mem_structure_im,self.mem_structure_om,0))
				return carry
			def not_zero(carry):
				bpos,bmem_im = self.optimise_mem_thickness(ind,10,False)
				bpos2,bmem_om = self.optimise_mem_thickness(ind,10,True)
				
				carry = carry.at[ind].set((bpos+bpos2)/2.0)
				carry = carry.at[ind+no_mins].set(min_zdist[ind]+(bpos-bpos2)/2.0)
				
				carry = carry.at[ind+no_mins*2].set(bmem_im)
				carry = carry.at[ind+no_mins*3].set(bmem_om)
				
				zdir = position_point_jit(0,min_poses[ind][2],min_poses[ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
				xydir =  position_point_jit(0,min_poses[ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
				position = jnp.concatenate([jnp.array([min_poses[ind][0],min_poses[ind][1]]),zdir,xydir])
				
				position_test = position.at[1].set((bpos+bpos2)/2.0)
				position_test = position_test.at[0].set(min_zdist[ind]+(bpos-bpos2)/2.0)
				heads = self.memt_heads
				h1_w = heads/6.0
				h2_w = heads/6.0
				h3_w = heads/6.0
				
				l_w = bmem_im
				meml = -l_w/2.0 -h1_w -h2_w-h3_w
				mem_structure_im = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
				
				l_w = bmem_om
				meml = -l_w/2.0 -h1_w -h2_w-h3_w
				mem_structure_om = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
				
				carry = carry.at[ind+no_mins*4].set(self.calc_pot_jit(position_test,mem_structure_im,mem_structure_om,0))
				
				return carry
			carry = jax.lax.cond(not self.dbmem,zero,not_zero,carry)
			return carry,ind
		carry,_ = jax.lax.scan(allmem_fun1,carry,jnp.arange(no_mins))
		self.new_memt_im = carry[no_mins*2:no_mins*3]
		self.new_memt_om = carry[no_mins*3:no_mins*4]
		new_poses = carry[:no_mins]
		new_zdists = carry[no_mins:no_mins*2]
		self.minima = self.minima.at[no_mins*3:no_mins*4,0].set(new_zdists)
		self.minima = self.minima.at[:no_mins,1].set(new_poses)
		
	#Calculates potential per bead for a paritcular final minima	
	def calc_pot_per_bead_ind(self,ind):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		min_curvs = mins[no_mins*4:,0]
		
		zdir = position_point_jit(0,min_poses[ind][2],min_poses[ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
		xydir =  position_point_jit(0,min_poses[ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
		position = jnp.concatenate([jnp.array([min_poses[ind][0],min_poses[ind][1]]),zdir,xydir,jnp.array([min_curvs[ind]])])
		
		heads = self.memt_heads
		h1_w = heads/6.0
		h2_w = heads/6.0
		h3_w = heads/6.0
				
		l_w = self.new_memt_im[ind]
		meml = -l_w/2.0 -h1_w -h2_w-h3_w
		mem_structure_im = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
		
		l_w = self.new_memt_om[ind]
		meml = -l_w/2.0 -h1_w -h2_w-h3_w
		mem_structure_om = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
		
		if(self.rank_shapes is not None):
			_,depth,ang1,ang2 = np.asarray(min_poses[ind])
			turn = np.asarray(self.rank_turns[ind])
			poses = position_point_jit(depth,ang1,ang2,self.p_surface_poses)@turn.T
			return 100.0*self.shape_pots(poses,rotate_spheres(0,ang1,ang2,self.p_spheres)@turn.T,*self.rank_shapes[ind],1)[:self.n_surf]
		return self.calc_pot_per_bead(position,mem_structure_im,mem_structure_om)[:self.n_surf]
	
	
	#Calculates the area of a convex hull
	def eval_chull(self,chull):
		chull0 = chull[0]
		mid = np.mean(chull0,axis=0)
		area = 0
		for i in range(chull0.shape[0]-1):
			lenny1 = np.linalg.norm(chull0[i]-mid)
			lenny2 = np.linalg.norm(chull0[i+1]-mid)
			area+= 0.5*lenny1*lenny2*np.sin(np.arccos(np.dot(chull0[i]-mid,chull0[i+1]-mid)/(lenny2*lenny1)))
		return area
	
	#A function for calculating the cross sectional area of a protein in the PG layer
	def area_calc_v2np(self,points):
		cen = np.mean(points,axis=0)
		disters = np.linalg.norm(points-cen,axis=1)
		dirs =  np.array([(points[ind]-cen)/disters[ind] for ind in range(points.shape[0])])
		f_ind = np.argmax(disters)
		f_point = points[f_ind]
		convex_hull = np.zeros((points.shape[0]+1),dtype=int)
		convex_hull[0] = f_ind
		convex_hull[-1] = 1
		
		
		while ((convex_hull[convex_hull[-1]-1] != convex_hull[0])+(convex_hull[-1]==1))*(convex_hull.shape[0]>10):
			disters = np.linalg.norm(points-points[convex_hull[convex_hull[-1]-1]],axis=1)
			dirs2 = np.array([(points[ind]-points[convex_hull[convex_hull[-1]-1]])/disters[ind] for ind in range(points.shape[0])])
			direr = dirs[convex_hull[convex_hull[-1]-1]]
			all_dots = np.zeros(dirs2.shape[0])
			for ind in range(dirs2.shape[0]):
				ang1 = np.arctan2(direr[1],direr[0])
				rot_mat = np.array([[np.cos(-ang1),-np.sin(-ang1)],[np.sin(-ang1),np.cos(-ang1)]])
				dt2 = np.dot(rot_mat,dirs2[ind][:2])
				ang2 = np.arctan2(dt2[1],dt2[0])
				all_dots[ind] = ang2
			all_dots = np.where(all_dots<0,all_dots+2*np.pi,all_dots)
			first = np.nanargmin(all_dots)
			convex_hull[convex_hull[-1]] = first
			convex_hull[-1] = convex_hull[-1]+1
		return convex_hull
		
	#Uses the above to create a graph
	def get_area_graph(self,min_ind,nums):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		ranger = jnp.abs(min_poses[min_ind][0]*np.cos(min_poses[min_ind][3]))
		xs = np.linspace(-ranger-self.mem_structure[0]+self.pg_thickness/2,ranger+self.mem_structure[0]-self.pg_thickness/2,nums)
		start_zdir = position_point_jit(0,min_poses[min_ind][2],min_poses[min_ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
		start_xydir =  position_point_jit(0,min_poses[min_ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
		test_pos = jnp.concatenate([jnp.array([min_poses[min_ind][0],min_poses[min_ind][1]]),start_zdir,start_xydir])
		all_areas = np.zeros(nums)
		
		zdist_temp = test_pos[0]
		in_depth = test_pos[1]
		ang1 = test_pos[2:5]
		ang2 = test_pos[5:7]
		ang1 /= jnp.linalg.norm(ang1)
		zdist = jnp.abs(zdist_temp*jnp.dot(ang1,jnp.array([0.0,0.0,1.0])))
		tester_poses = np.array(position_pointv2_jit(in_depth,ang1,ang2,self.surface_poses))
		
		
		for i,x in enumerate(xs):
			testing = tester_poses[tester_poses[:,2]>x-self.pg_thickness/2]
			testing = testing[testing[:,2]<x+self.pg_thickness/2]
			testing[:,2] = 0
			
			chull = self.area_calc_v2np(np.array(testing))
			hull_pts = chull[:chull[-1]]
			
			all_areas[i] = self.eval_chull(testing[[hull_pts]])
		return all_areas,xs
		
	#Getting the area at the minima
	def get_area_pos(self,min_ind,pos):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		start_zdir = position_point_jit(0,min_poses[min_ind][2],min_poses[min_ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
		start_xydir =  position_point_jit(0,min_poses[min_ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
		test_pos = jnp.concatenate([jnp.array([min_poses[min_ind][0],min_poses[min_ind][1]]),start_zdir,start_xydir])		
		zdist_temp = test_pos[0]
		in_depth = test_pos[1]
		ang1 = test_pos[2:5]
		ang2 = test_pos[5:7]
		ang1 /= jnp.linalg.norm(ang1)
		zdist = jnp.abs(zdist_temp*jnp.dot(ang1,jnp.array([0.0,0.0,1.0])))
		tester_poses = np.array(position_pointv2_jit(in_depth,ang1,ang2,self.surface_poses))
		
		testing = tester_poses[tester_poses[:,2]>pos-self.pg_thickness/2]
		testing = testing[testing[:,2]<pos+self.pg_thickness/2]
		testing[:,2] = 0
		
		chull = self.area_calc_v2np(np.array(testing))
		hull_pts = chull[:chull[-1]]
	
		return self.eval_chull(testing[[hull_pts]])
	
	#Functionto get all the PG layer position across different minima
	def get_all_pg_pos(self,orient_dir,pg_guess):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_zdist = jnp.abs(mins[no_mins*3:,0])
		min_poses = mins[:no_mins]
		self.pg_poses = np.zeros(no_mins)
		no_areas = 25
		self.all_areas = np.zeros((no_mins,2,no_areas))
		def pg_fun(carry,ind):
			heads = self.memt_heads
			h1_w = heads/6.0
			h2_w = heads/6.0
			h3_w = heads/6.0
			
			l_w = self.new_memt_im[ind]
			meml = -l_w/2.0 -h1_w -h2_w-h3_w
			mem_structure_im = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
			
			l_w = self.new_memt_om[ind]
			meml = -l_w/2.0 -h1_w -h2_w-h3_w
			mem_structure_om = jnp.array([meml,meml+h1_w,meml+h2_w+h1_w,meml+h2_w+h1_w+h3_w,meml+h2_w+h1_w+h3_w+l_w,meml+h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+h1_w+2*h3_w+l_w,meml+2*h2_w+2*h1_w+2*h3_w+l_w])
			
			pg_pos,pg_xs = self.get_pg_pos(400,ind,mem_structure_im,mem_structure_om,pg_guess)
			return carry,jnp.array([pg_pos,pg_xs])
		_,self.pg_poses = jax.lax.scan(pg_fun,0,jnp.arange(no_mins))
		
		for ind in range(no_mins):
			areas,area_xs = self.get_area_graph(ind,no_areas)
			self.all_areas[ind] = np.array([areas,area_xs])
		
	#This function is used approximate the minima depth. It looks only at the potential when insertion depth is changed.
	def approx_minima_depth(self,min_ind,rank_dir,orient_dir):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		curv = mins[no_mins*4+min_ind,0]
		start_zdir = position_point_jit(0,min_poses[min_ind][2],min_poses[min_ind][3],jnp.array([[0.0,0.0,1.0]]))[0]
		start_xydir =  position_point_jit(0,min_poses[min_ind][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]	
		in_depth = min_poses[min_ind][1]
		lean = self.lean()
		pot_graph,zs,in_depth_ind = lean.z_pot_graph(150,150,start_zdir,start_xydir,in_depth,curv)

		pot_graph = np.asarray(pot_graph)
		in_depth_ind = int(in_depth_ind)
		#The curves are only drawn when they are kept (not with -sl): drawing them takes longer than finding them
		if not self.dbmem and getattr(self,"make_plots",True):
			pots_cs,cs= lean.c_pot_plot(150,start_zdir,start_xydir,in_depth)
			
			
			plt.plot(cs/10,pots_cs)
			plt.ylabel("Potential energy")
			plt.xlabel("Z")
			plt.title("Potential energy against curvature")
			plt.tight_layout()
			plt.savefig(rank_dir+"curv_potential_curve.png")
			plt.clf()
		
		if getattr(self,"make_plots",True):
			plt.plot(zs,pot_graph)
			plt.ylabel("Potential energy")
			plt.xlabel("Z")
			plt.title("Potential energy against z position relative to centre of membrane")
			plt.tight_layout()
			plt.savefig(rank_dir+"Z_potential_curve.png")
			plt.clf()
		
		if(in_depth_ind > 148):
			in_depth_ind = 148
		elif(in_depth_ind < 1):
			in_depth_ind = 1
		minn = np.max(pot_graph[:in_depth_ind])-pot_graph[in_depth_ind]
		maxx = np.max(pot_graph[in_depth_ind:])-pot_graph[in_depth_ind]
		diss = min(minn,maxx)	
		return diss,pot_graph[in_depth_ind]
		
	#A function that runs the above on all minima
	#-dm: poses with transmembrane segments in both membranes come first, unless that costs over MOST in potential. One
	#membrane can also end up empty, a pose for -dm in name only, which a complex solved in part can score as well in: TOC-TIC
	#7XZI has a potential of -14 in both membranes and -8 in neither. Of those, one with its barrels in the outer membrane
	#(+z) and not in the inner one comes first, as the potential hardly tells the two membranes apart. helices, rings: the
	#middles of the protein's hydrophobic helices and of its barrels, in the frame of all_poses
	def put_both_membranes_first(self,helices,rings):
		mins = np.array(self.minima)
		n = mins.shape[0]//5
		pots = mins[2*n:3*n,0]
		fits = np.zeros(n,int)
		for i in range(n):
			half = abs(float(mins[3*n+i,0]))
			hold = lambda points,c: len(points) > 0 and np.any(np.abs(np.asarray(position_point_jit(mins[i][1],mins[i][2],mins[i][3],jnp.asarray(points)))[:,2]-c) < two_membranes.BELT)
			if 2*half > two_membranes.MIN_CLEAR and all(hold(helices,c) or hold(rings,c) for c in (-half,half)):
				fits[i] = 2 if len(helices) > 0 and hold(rings,half) and not hold(rings,-half) else 1
		fits[pots >= pots[0]+MOST_FOR_BOTH] = 0
		order = np.argsort(-fits,kind="stable")
		if not fits.any():
			print("No pose has transmembrane segments in both membranes")
		elif order[0] != 0:
			print("Rank %d put first: it has %s (potential %.1f, against %.1f)"%(order[0]+1,"barrels in the outer membrane and helices in the inner one" if fits.max() == 2 else "transmembrane segments in both membranes",pots[order[0]],pots[0]))
		self.minima = jnp.asarray(np.concatenate([mins[k*n:(k+1)*n][order] for k in range(5)]))
		self.minima_ind = self.minima_ind[order]

	def approx_minima_depth_all(self,scaler,orient_dir):
		mins = jnp.array(self.minima)
		no_mins = (mins.shape[0]//5)
		disses = np.zeros(no_mins)
		pots = np.zeros(no_mins)
		for ind in range(no_mins):
			if(not os.path.exists(orient_dir+"Rank_"+str(ind+1)+"/")):
				os.mkdir(orient_dir+"Rank_"+str(ind+1)+"/")
			rank_dir = orient_dir+"Rank_"+str(ind+1)+"/"
			diss,pot = self.approx_minima_depth(ind,rank_dir,orient_dir)
			disses[ind] = diss
			pots[ind] = pot
		self.re_rank_pots = pots
		self.re_rank_disses = disses
		max_pot = np.max(pots)
		pots = pots - max_pot
		disses = (disses*scaler +max_pot)
		self.re_rank_vals = disses*disses+pots*pots
		
		
	#Builds a CG system using insane
	def build_oriented(self,orient_dir,build_args,insane_path):
		mins = np.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		min_zdist = mins[no_mins*3:,0]
		min_curvs = mins[no_mins*4:,0]/10
		no_build = min(self.build_no,no_mins)
		for i in range(no_build):
			rank_dir = orient_dir+"Rank_"+str(i+1)+"/"
			zdist = min_zdist[i]/10
			
			start_zdir = position_point_jit(0,min_poses[i][2],min_poses[i][3],jnp.array([[0.0,0.0,1.0]]))[0]
			start_xydir =  position_point_jit(0,min_poses[i][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
			posi = jnp.zeros(7)
			posi = posi.at[2:5].set(start_zdir)
			posi = posi.at[5:7].set(start_xydir)
			x_min,x_max,y_min,y_max,z_min,z_max = self.get_extent(posi)
			#Box: the protein's extent plus padding on each side, 2 nm of lipid (x/y) and 2 nm of water (z). For a curved
			#membrane (-c) Insane4MemPrO makes it as much larger as the membrane needs to level out and for its rise.
			#-x/-y/-z or -box in -bd_args are used as they are, and only the dimensions not given are set here
			pad_xy,pad_z = 20,20
			box_str = ""
			if(not re.search(r"(^|\s)-box(\s|$)",build_args)):
				for dim,length in (("x",(2*pad_xy+x_max-x_min)/10.0),("y",(2*pad_xy+y_max-y_min)/10.0),("z",(2*pad_z+z_max-z_min)/10.0)):
					if(not re.search(r"(^|\s)-"+dim+r"(\s|$)",build_args)):
						box_str += " -"+dim+" "+str(round(float(length),3))
			rank_flip = self.rank_flips[i] if i < len(self.rank_flips) else self.flip
			#Turning the protein over turns the membrane's curvature over with it
			curv_str = " -curv "+str(10*np.abs(min_curvs[i]))+",0.1,"+str(rank_flip*np.sign(min_curvs[i]-1e-9))
			if(self.rank_shapes is not None and abs(self.rank_shapes[i][0]-self.rank_shapes[i][1]) > 1e-9):
				curv_str = " -curv_xy %.6f,%.6f"%tuple(10*rank_flip*self.rank_shapes[i])
			print("Building rank "+str(i+1)+" with Insane4MemPrO:")
			cg_sys_dir = rank_dir+"CG_System_rank_"+str(i+1)+"/"
			run_str = shlex.quote(sys.executable)+" "+shlex.quote(insane_path)+" "+build_args.strip()+" -o "+shlex.quote(cg_sys_dir+"CG-system.gro")+" -p "+shlex.quote(cg_sys_dir+"topol.top")+" -f "+shlex.quote(cg_sys_dir+"protein-cg.pdb")+box_str+curv_str
			if(zdist > 1e-6):
				run_str += " -ps "+str(zdist)
			#Thickness between phosphate planes (nm) for Insane4MemPrO -footprint map: MemPrO's thickness is the
			#hydrophobic thickness plus 10 A of headgroups. Insane's first membrane (-l/-u, at -ps) is the one written at
			#negative z, MemPrO's outer membrane unless the output is flipped (-flip).
			if(not re.search(r"(^|\s)-mt(\s|$)",build_args)):
				mt_im = (self.memt_heads+float(self.new_memt_im[i]))/10.0
				mt_om = (self.memt_heads_om+float(self.new_memt_om[i]))/10.0
				if(zdist > 1e-6):
					mt_first,mt_second = (mt_om,mt_im) if rank_flip > 0 else (mt_im,mt_om)
					run_str += " -mt "+str(round(mt_first,3))+","+str(round(mt_second,3))
				else:
					run_str += " -mt "+str(round(mt_im,3))
			if(self.pg_layer_pred):
				ps = self.pg_poses[i][0]
				xs_pg = self.pg_poses[i][1]
				pg_pos = -xs_pg[jnp.argmin(ps)]
				run_str += " -pgl_z "+str(pg_pos/10.0)+" -o_f "+shlex.quote(cg_sys_dir)
				#print()
			err_val = os.system(run_str)
			if(err_val != 0):
				print("WARNING: There was an error when trying to build the system. Check -bd_args are correct.")
	#Writes a pdb using a given file as a template and replacing positions
	def write_oriented(self,temp_fn,orient_dir,run_cmd,flip,sidedness="auto",uni=None,best_only=False):
		self.flip = flip
		lfile = open(temp_fn,"r")
		content = lfile.read()
		lfile.close()
		content = content.split("\n")
		#Bead names, residues and chains of the beads in self.all_poses (same order), for -side
		side_meta = []
		uni_meta = []
		for c in content:
			if len(c) > 54 and "[" not in c and c.startswith("ATOM"):
				pos = np.array([float(c[30:38]),float(c[38:46]),float(c[46:54])])
				if(not np.any(np.isnan(pos))):
					side_meta.append((c[12:16],c[17:21],int(c[22:26]),c[21]))
					if uni is not None:
						uni_meta.append((c[12:16],c[17:21],c[22:27],c[21]))
		#Each rank's turn: -flip, times -1 where -side auto turns the protein over. A turn is 180 degrees about x
		#(y and z change sign), not a mirror image
		self.rank_flips = []
		

		mins = np.array(self.minima)
		no_mins = (mins.shape[0]//5)
		min_poses = mins[:no_mins]
		min_hits = mins[no_mins:no_mins*2,0]
		min_hits = 100*min_hits/(np.sum(min_hits))
		min_pots = mins[no_mins*2:no_mins*3,0]
		min_zdist = np.abs(mins[no_mins*3:no_mins*4,0])
		min_curvs = mins[no_mins*4:,0]/10

		
		
		npmem_im = np.array(self.new_memt_im)
		npmem_om = np.array(self.new_memt_om)
		npsurf = np.array(self.surface)

		ranks = open(os.path.join(orient_dir,"orientation.txt"),"w")
		all_orients = open(os.path.join(orient_dir,"orientations.pdb"),"w")
		ranks.write("Generated by command: "+run_cmd+"\n")
		ranks.write("Rank \t Relative potential \t % hits \t Re-rank pots \t Re-rank minima depth \t Re-rank values\n")# \t force max + \t force max -\n")
		for i in range(min(1, no_mins) if best_only else no_mins):
			if(not os.path.exists(orient_dir+"Rank_"+str(i+1)+"/")):
				os.mkdir(orient_dir+"Rank_"+str(i+1)+"/")
			rank_dir = orient_dir+"Rank_"+str(i+1)+"/"
			infos = open(os.path.join(rank_dir,"info_rank_"+str(i+1)+".txt"),"w")
			infos.write("Iter-Membrane distance (for -dm only): "+str(form(2*min_zdist[i]))+" A \n")
			infos.write("Potential Energy (rel): "+str(form(min_pots[i]))+"\n")
			infos.write("(Inner) Membrane Thickness: "+str(form(10+self.new_memt_im[i]))+" A \n")
			infos.write("Outer Membrane Thickness (for -dm only): "+str(form(10+self.new_memt_om[i]))+" A \n")
			infos.write("Re-rank Pots (for not -dm only): "+str(form(self.re_rank_pots[i]))+"\n")
			infos.write("Re-rank minima depth (for not -dm only): "+str(form(self.re_rank_disses[i]))+"\n")
			infos.write("Re-rank final values (for not -dm only): "+str(form(self.re_rank_vals[i]))+"\n")
			
			start_zdir = position_point_jit(0,min_poses[i][2],min_poses[i][3],jnp.array([[0.0,0.0,1.0]]))[0]
			start_xydir =  position_point_jit(0,min_poses[i][2],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
			
			orient_poses = np.array(position_point_jit(min_poses[i][1],min_poses[i][2],min_poses[i][3],self.all_poses))
			curv_x,curv_y = (min_curvs[i],min_curvs[i]) if self.rank_shapes is None else (float(c) for c in self.rank_shapes[i])
			if(self.rank_turns is not None):
				orient_poses = orient_poses@self.rank_turns[i].T
			side_note = "off (-side off)"
			rank_flip = flip
			if(sidedness == "auto" and self.dbmem):
				side_note = "not used with -dm (the membranes say which side is which)"
			elif(sidedness == "auto"):
				names,resns,nums,chs = zip(*side_meta)
				side,reasons,side_warning = membrane_side(orient_poses,names,resns,nums,chs,float(npmem_im[i])/2)
				evidence = "; ".join(reasons) if reasons else "no lipid anchors or beta-barrel"
				if(side == 0):
					side_note = "undecided, "+(side_warning or "no evidence")+" ("+evidence+"); orientation kept"
				else:
					rank_flip = flip*side
					down_side = "cytoplasmic" if reasons[-1].startswith("helical") else "periplasmic"
					side_note = ("turned over" if side < 0 else "kept")+", "+down_side+" side at -z ("+evidence+")"+("; "+side_warning if side_warning else "")
				#Every rank's verdict is in its info file; rank 1 is printed
				if(i == 0):
					print(("WARNING: " if side_warning else "")+"Sidedness (rank 1): "+side_note+(". Check which way up it is and use -flip if needed." if side_warning else ""))
			if uni is not None:
				# Remove the manual flip from the starting sign. Apply it last.
				rank_flip,uni_note = uniprot_side.choose(uni,i+1,uni_meta,orient_poses,rank_flip*flip,flip)
				side_note += " (initial)\n"+uni_note
			self.rank_flips.append(rank_flip)
			#As the structure is written: turning the protein over turns a dome into a bowl
			infos.write("Global curvature (-c): %.6f A^-1 \n"%(rank_flip*min_curvs[i]+0.0))
			if(self.rank_shapes is not None):
				infos.write("Curvature along x and y (-c): %.6f %.6f A^-1 \n"%(rank_flip*curv_x+0.0,rank_flip*curv_y+0.0))
				if(i == 0):
					infos.write("Membrane shape (-cs): "+self.shape_note+"\n")
			infos.write("Sidedness (-side): "+side_note+"\n")
			ranks.write(str(i+1)+"\t "+str(form(min_pots[i]))+"\t"+str(form(min_hits[i]))+"\t"+str(form(self.re_rank_pots[i]))+"\t"+str(form(self.re_rank_disses[i]))+"\t"+str(form(self.re_rank_vals[i]))+"\n")#+"\t"+str(pm)+"\t"+str(mm)+"\n")
			new_file = open(os.path.join(rank_dir,"oriented_rank_"+str(i+1)+".pdb"),"w")
			if(curv_x != 0 or curv_y != 0):
				#Read by MemPrOD
				new_file.write("REMARK   MEMPRO CURVATURE X Y %10.6f %10.6f\n"%(rank_flip*curv_x+0.0,rank_flip*curv_y+0.0))
			if(self.build_no > i):
				cg_sys_dir = rank_dir+"CG_System_rank_"+str(i+1)
				if(not os.path.exists(cg_sys_dir)):
					os.mkdir(cg_sys_dir)
				new_file_b = open(os.path.join(cg_sys_dir,"protein-cg.pdb"),"w")
			count = 0
			count2 = 0
			neww = False
			prev_num = -1
			strr = ""
			strc = ""
			count_pb =-1
			pot_pb = np.zeros(self.surface_poses.shape[0])
			
			if(not self.curva and self.write_bfac):
				pot_pb = self.calc_pot_per_bead_ind(i)
				pot_pb = np.array(pot_pb)
			for c in content:
				if len(c) > 54 and "[" not in c and c.startswith("ATOM"):
					zpos = c[46:54]
					ypos = c[38:46]
					xpos = c[30:38]
					res = c[17:21].strip()
					atom_num = int(c[22:26].strip())
					b_val = float(c[60:66].strip())
					pos = np.array([float(xpos.strip()),float(ypos.strip()),float(zpos.strip())])
					if(not np.any(np.isnan(pos))):
						xp = "%.3f" % (orient_poses[count][0])
						yp = "%.3f" % (rank_flip*orient_poses[count][1])
						zp = "%.3f" % (rank_flip*orient_poses[count][2])
						if(atom_num != prev_num):
							if(neww):
								strr += three2one(res)
								strc += "T"
							else:
								strr += three2one(res)
								strc += "N"
							neww = False
						bbp = "%.3f" % (b_val)
						if(self.dbmem):
							if((npmem_im[i]/2 > orient_poses[count][2]+min_zdist[i] >-npmem_im[i]/2) or (npmem_om[i]/2 > orient_poses[count][2]-min_zdist[i] >-npmem_om[i]/2)):
								neww = True
						else:
							if(npmem_im[i]/2 > orient_poses[count][2] >-npmem_im[i]/2):
								neww = True
						if(not self.curva and self.write_bfac):
							if(npsurf[self.map_to_beads[count]] == 1):
								count_pb += 1
								no_bead = int(np.sum(npsurf[:self.map_to_beads[count]]))
								bbp = "%.3f" % (pot_pb[no_bead])
							else:
								bbp = "%.3f" % (0)
						
						new_c = c[:30]+(" "*(8-len(xp)))+xp+(" "*(8-len(yp)))+yp+(" "*(8-len(zp))) +zp+c[54:60]+"%6.2f"%float(bbp)+c[66:]+"\n"						
						new_file.write(new_c)
						all_orients.write(new_c)
						if(self.build_no > i):
							new_file_b.write(new_c)
						count += 1
					prev_num = atom_num
			infos.write("Transmembrane residues (T):\n")
			infos.write(strr+"\n")
			infos.write(strc+"\n")
			grid_num = 50
			xs = jnp.linspace(-100,100,grid_num)
			ys = jnp.linspace(-100,100,grid_num)
			grid = []
			grid2 = []
			grid_norm = []
			
			xext = max(np.max(orient_poses[:,0]),-np.min(orient_poses[:,0]))
			yext = max(np.max(orient_poses[:,1]),-np.min(orient_poses[:,1]))
			big_ext = max(xext,yext)+10
			
			if(curv_x == 0 and curv_y == 0):
				rader = np.inf
			else:
				rader = np.abs(1/min_curvs[i]) if min_curvs[i] != 0 else np.inf
			if(big_ext < rader):
				anger = np.arcsin(big_ext/rader)
			else:
				anger = np.pi
			
			if(abs(curv_x-curv_y) > 1e-9):
				xyz,norms = torus_patch(0.4,big_ext,curv_x,curv_y)
			elif(min_curvs[i] > 0):
				xyz,norms = SphereGridN(0.4,anger,rader)
				xyz[:,2] *= -1
			elif(min_curvs[i] < 0):
				xyz,norms = SphereGridN(0.4,anger,rader)
				norms[:,:2] *= -1
			else:
				xyz,norms = DiskGrid(0.4,big_ext)
			count = 0
			xs = np.array(xs)
			ys = np.array(ys)
			for zind in range(2):
				zz = (2*zind)-1
				mem_totals = [float(self.memt_heads_om+npmem_om[i]),float(self.memt_heads+npmem_im[i])]
				mem_tails = [float(npmem_om[i]),float(npmem_im[i])]
				if(zz == 1 or abs(min_zdist[i]) > 1e-5):
					for xi in range(xyz.shape[0]):
						pos = xyz[xi]
						norma = norms[xi]
						zs = [mem_totals[zind]/2.0+zz*min_zdist[i],mem_tails[zind]/2.0+zz*min_zdist[i],-mem_tails[zind]/2.0+zz*min_zdist[i],-mem_totals[zind]/2.0+zz*min_zdist[i]]
						for xk in zs:
							count += 1
							count_str = (6-len(str(count)))*" "+str(count)
							c = "ATOM "+count_str+" BB   DUM Z   1       0.000   0.000  15.000  1.00  0.00" 
							xp = "%.3f" % (pos[0]+xk*norma[0])
							yp = "%.3f" % (rank_flip*(pos[1]+xk*norma[1]))
							zp = "%.3f" % (rank_flip*(pos[2]+xk*norma[2]))
							new_c = c[:30]+(" "*(8-len(xp)))+xp+(" "*(8-len(yp)))+yp+(" "*(8-len(zp))) +zp+c[54:]+"\n"	
							new_file.write(new_c)
							all_orients.write(new_c)
			if(abs(min_zdist[i])>1e-5 and self.pg_layer_pred): 
				ps = self.pg_poses[i][0]
				xs_pg = self.pg_poses[i][1]
				plt.plot(-xs_pg[jnp.abs(ps)<3000],ps[jnp.abs(ps)<3000])
				bot,top = plt.ylim()
				plt.title("Potential energy of PG layer at z")
				plt.ylabel("Potential energy(rel)")
				plt.xlabel("z")
				plt.tight_layout()
				plt.savefig(rank_dir+"PG_potential_curve.png")
				plt.clf()
				
				areas = self.all_areas[i][0]
				xs_areas = self.all_areas[i][1]
				plt.plot(xs_areas,areas)
				bot,top = plt.ylim()
				plt.title("Cross-sectional area at z")
				plt.ylabel("Area (A^2)")
				plt.xlabel("z")
				plt.tight_layout()
				plt.savefig(rank_dir+"cross-section_area_curve.png")
				plt.clf()
				
				
				pg_pos = -xs_pg[jnp.argmin(ps)]
				area = self.get_area_pos(i,pg_pos)
				infos.write("PG layer position (for -pg only): "+str(form(pg_pos))+" A \n")
				infos.write("Cross-sectional area in PG layer (for -pg only): "+str(form(area))+" A^2 \n")
				xyz,norms = DiskGrid(0.4,big_ext)
				for pos in xyz:
					count += 1
					count_str = (6-len(str(count)))*" "+str(count)
					c = "ATOM "+count_str+" BB   PGL Z   1       0.000   0.000  15.000  1.00  0.00" 
					xp = "%.3f" % (pos[0])
					yp = "%.3f" % (rank_flip*pos[1])
					zpa = np.format_float_positional(rank_flip*(pg_pos+self.pg_thickness/2),precision=3)
					zpb = np.format_float_positional(rank_flip*(pg_pos-self.pg_thickness/2),precision=3)
					zpa += "0"*(3-len((zpa.split(".")[1])))
					zpb += "0"*(3-len((zpb.split(".")[1])))
					new_c = c[:30]+(" "*(8-len(xp)))+xp+(" "*(8-len(yp)))+yp+(" "*(8-len(zpa))) +zpa+c[54:]+"\n"	
					new_file.write(new_c)
					all_orients.write(new_c)
					new_c = c[:30]+(" "*(8-len(xp)))+xp+(" "*(8-len(yp)))+yp+(" "*(8-len(zpb))) +zpb+c[54:]+"\n"	
					new_file.write(new_c)
					all_orients.write(new_c)
			new_file.close()
			all_orients.write("TER\nEND\n")
			infos.close()
		ranks.close()
		all_orients.close()


	

	#A function that makes grids for the output graphs
	def make_graph_grids(self,angs,grid_size):
		new_minima_types = jnp.zeros_like(self.minima_types)
		no_mins = self.minima_ind_c.shape[0]
		no_mins2 = self.minima_ind.shape[0]
		
		minima_ind_inv = jnp.array([jnp.arange(no_mins2)[self.minima_ind==i][0] for i in range(no_mins2)])
		minima_ind_c_inv = jnp.array([jnp.arange(no_mins)[self.minima_ind_c==i][0] for i in range(no_mins)])
		
		def new_minima_types_fun(new_minima_types,ind):
			new_minima_types = new_minima_types.at[ind].set(minima_ind_c_inv[self.minima_types_c[minima_ind_inv[self.minima_types[ind]-1]]-1])
			return new_minima_types,ind
		
		new_minima_types,_ = jax.lax.scan(new_minima_types_fun,new_minima_types,jnp.arange(grid_size))
		pot_grid = jnp.zeros(grid_size)
		def set_pot_grid(pot_grid,ind):
			pot_grid = pot_grid.at[ind].set(self.minima_c[no_mins*2+new_minima_types[ind],0])
			return pot_grid,ind
		pot_grid,_ = jax.lax.scan(set_pot_grid,pot_grid,jnp.arange(grid_size))
		devs = jnp.zeros(no_mins)
		ep = 1-1e-6
		def get_min_devs(devs,ind):
			sposind_p = position_point_jit(0,self.minima_c[ind+1][2],self.minima_c[ind+1][3],jnp.array([[0,0,1]]))
			sposind = position_point_jit(0,-self.minima_c[ind+1][2],0,sposind_p)[0]
			sposo_p = position_point_jit(0,self.minima_c[0][2],self.minima_c[0][3],jnp.array([[0,0,1]]))
			sposo = position_point_jit(0,-self.minima_c[0][2],0,sposo_p)[0]
			dev1 = jnp.arccos(jnp.dot(sposind,sposo)*ep)
			dev2 = jnp.abs(self.minima_c[ind+1][0]-self.minima_c[0][0])/100
			devs = devs.at[ind+1].set(dev1+dev2)
			return devs,ind
		devs,_ = jax.lax.scan(get_min_devs,devs,jnp.arange(no_mins))
		
		color_grid = jnp.zeros((grid_size,3),dtype="float64")
		def color_grid_fun_2(color_grid,ind):
			colr = 1.0
			colg = 1-devs[new_minima_types[ind]]/3
			colb = 1-devs[new_minima_types[ind]]/3

			def gone(col):
				col = 1.0
				return col
			def lone(col):
				return col
			
			def lzero(col):
				col=0.0
				return col
			def gzero(col):
				return col
				
			colr = jax.lax.cond(colr > 1, gone,lone,colr)
			colg = jax.lax.cond(colg > 1, gone,lone,colg)
			colb = jax.lax.cond(colb > 1, gone,lone,colb)
	 
			colr = jax.lax.cond(colr < 0, lzero,gzero,colr)
			colg = jax.lax.cond(colg < 0, lzero,gzero,colg)
			colb = jax.lax.cond(colb < 0, lzero,gzero,colb)
			color_grid = color_grid.at[ind].set(jnp.array([colr,colg,colb]))
			return color_grid,ind
			
		color_grid,_ = jax.lax.scan(color_grid_fun_2,color_grid,jnp.arange(color_grid.shape[0]))
		
		return pot_grid,color_grid
	
	
#Registering the class as a pytree node for JAX
tree_util.register_pytree_node(MemBrain,MemBrain._tree_flatten,MemBrain._tree_unflatten)
tree_util.register_pytree_node(PDB_helper,PDB_helper._tree_flatten,PDB_helper._tree_unflatten)

#A helper function that writes an arbitrary PDB file
def write_point(points,fn,orient_dir):
	new_file = open(os.path.join(orient_dir,fn),"w")
	count = 0
	for i in points:
		count += 1
		count_str = (6-len(str(count)))*" "+str(count)
		c = "ATOM "+count_str+" BB   DUM     1       0.000   0.000  15.000  1.00  0.00" 
		xp = np.format_float_positional(i[0],precision=3)
		yp = np.format_float_positional(i[1],precision=3)
		zp = np.format_float_positional(i[2],precision=3)
		xp += "0"*(3-len((xp.split(".")[1])))
		yp += "0"*(3-len((yp.split(".")[1])))
		zp += "0"*(3-len((zp.split(".")[1])))
		new_c = c[:30]+(" "*(8-len(xp)))+xp+(" "*(8-len(yp)))+yp+(" "*(8-len(zp))) +zp+c[54:]+"\n"	
		new_file.write(new_c)
	new_file.close()
	
	
#A sigmoid function
def sigmoid(x,grad):
	#Clipped as before, but jax.nn.sigmoid is overflow-safe: exp(100) is inf in 32-bit floats and gave NaN gradients
	return jax.nn.sigmoid(jnp.clip(x*grad,-100.0,100.0))
	
sj = jax.jit(sigmoid)


#Setting up quaternions for rotations later
def qmul(q1,q2):
	part1 = q1[0]*q2
	part2 = jnp.array([-q1[1]*q2[1],q1[1]*q2[0],-q1[1]*q2[3],q1[1]*q2[2]])
	part3 = jnp.array([-q1[2]*q2[2],q1[2]*q2[3],q1[2]*q2[0],-q1[2]*q2[1]])
	part4 = jnp.array([-q1[3]*q2[3],-q1[3]*q2[2],q1[3]*q2[1],q1[3]*q2[0]])
	return part1+part2+part3+part4
qmul_jit = jax.jit(qmul)	


def qcong(q1):
	q1 = q1.at[1:].set(-1*q1[1:])
	return q1
qcong_jit = jax.jit(qcong)

#function for calculating potential between two charged sheets
@partial(jax.jit,static_argnums=(1,2,3))
def potential_between_sheets(rdist,grid_size,extent,cc):
	xs = jnp.linspace(-extent,extent,grid_size)
	tot_pot = 0
	def pbs1(tot_pot,ind):
		ind_fix1=ind
		def pbs2(tot_pot,ind):
			point_a = jnp.array([xs[ind],xs[ind_fix1],0.0])
			ind_fix2 = ind
			def pbs3(tot_pot,ind):
				ind_fix3 = ind
				def pbs4(tot_pot,ind):
					point_b = jnp.array([xs[ind_fix3],xs[ind],rdist])
					tot_pot += (extent/grid_size)*(extent/grid_size)*(extent/grid_size)*(extent/grid_size)/jnp.linalg.norm(point_a-point_b)
					return tot_pot,ind
				tot_pot,_=jax.lax.scan(pbs4,tot_pot,jnp.arange(grid_size))
				return tot_pot,ind
			tot_pot,_=jax.lax.scan(pbs3,tot_pot,jnp.arange(grid_size))
			return tot_pot,ind
		tot_pot,_=jax.lax.scan(pbs2,tot_pot,jnp.arange(grid_size))
		return tot_pot,ind
	tot_pot,_=jax.lax.scan(pbs1,tot_pot,jnp.arange(grid_size))
	return tot_pot*cc
	
#A function for positioning a set of points
def _position_point(in_depth,ang1,ang2,poses):
	pos_num = poses.shape[0]
	new_num = pad_num(poses)

	direc1 = jnp.array([0,0,1],dtype="float64")
	direc2 = jnp.array([1,0,0],dtype="float64")
	rot1q = jnp.array([jnp.cos(ang1/2),direc1[0]*jnp.sin(ang1/2),direc1[1]*jnp.sin(ang1/2),direc1[2]*jnp.sin(ang1/2)])
	rot2q = jnp.array([jnp.cos(ang2/2),direc2[0]*jnp.sin(ang2/2),direc2[1]*jnp.sin(ang2/2),direc2[2]*jnp.sin(ang2/2)])
	rot1qi = qcong_jit(rot1q)
	rot2qi = qcong_jit(rot2q)
	rotated_poses = poses.copy()
	@jax.vmap
	def postion_fun_1(ind):
		p_to_rot = ind
		qp = jnp.array([0,p_to_rot[0],p_to_rot[1],p_to_rot[2]])
		rot_qp1 = qmul_jit(rot1q,qmul_jit(qp,rot1qi))
		rot_qp = qmul_jit(rot2q,qmul_jit(rot_qp1,rot2qi))
		rot_p = rot_qp[1:]
		return rot_p
	rotated_poses = postion_fun_1(rotated_poses)
	rotated_poses = rotated_poses.at[:,2].set(rotated_poses[:,2]-in_depth)
	
	return rotated_poses



#A function for positioning a set of points (in a smoother manner as this is better for minimisation)
#The tightest curvature a membrane is fitted with, a radius of 57 A: MemPrOD needs over 55 A
MAX_CURVATURE = 0.0175
#How much better a more curved shape has to score (0.8 of the well's depth less the potential, which is how MemPrO's
#re-ranking weighs the two). Proteins that
#are in flat membranes gain up to about 50, or a fifth of the well, from curvature that MemPrOD's deformations also give
#(OmpF, TMEM16, CLC); an ATP synthase dimer or Piezo gains 200 to 1000
SHAPE_MARGIN = 75.0
#and the potential alone by over this
POTENTIAL_MARGIN = 50.0
#A symmetry axis counts for the membrane's shape and the protein's tilt if it relates over this fraction of the protein
SHARED_SYMMETRY = 0.5
#A well deeper than this says no more about a pose: a large soluble domain deepens it to over 1000 wherever the membrane
#would have to pass over it, which would hide poses with a much lower potential
DEEP_WELL = 300.0
#and between two shapes, a deeper well counts for at most this
WELL_GAIN = 100.0
#A protein with a potential below this in a flat membrane is not tried in a curved one (-cs auto)
FLAT_POTENTIAL = -15.0

#-dm: how much higher the potential of a pose with segments in both membranes may be than the best of the others
MOST_FOR_BOTH = 100.0
#-dm: degrees between the protein's long axis and its transmembrane segments, over which the segments decide what is along z
AXIS_MISS = 45.0

#Rotation matrix that turns a direction onto z
def turn_to_z(direc):
	direc = np.asarray(direc,dtype=float)/np.linalg.norm(direc)
	if(direc[2] < -1+1e-9):
		return np.diag([1.0,-1.0,-1.0])
	v = np.cross(direc,[0.0,0.0,1.0])
	vx = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
	return np.eye(3)+vx+vx@vx/(1.0+direc[2])

#Rotation matrix for a turn of |vec| radians about vec
def rotation_of(vec):
	ang = jnp.sqrt(jnp.sum(vec*vec)+1e-16)
	x,y,z = vec/ang
	cross = jnp.array([[0.0,-z,y],[z,0.0,-x],[-y,x,0.0]])
	return jnp.eye(3)+jnp.sin(ang)*cross+(1-jnp.cos(ang))*cross@cross

#Height of a point above a circle through the origin with its centre at z = -1/curv, in the plane of a (along the
#membrane) and h (across it), along the circle's normal. Written so that it is exact and smooth through curv = 0
def arc_height(a,h,curv):
	return (curv*(a*a+h*h)+2*h)/(1+jnp.sqrt(curv*curv*a*a+(1+curv*h)**2+1e-12))

#Height of points above a curved membrane's midplane, along its normal. The midplane passes through the origin, where it
#is level and its curvature is curv_x along x and curv_y along y (1/A, above 0 where it falls away from the origin). It
#is a patch of a torus, on which the distance is exact: a sphere where the two are equal, a ridge where one is 0 and a
#saddle where their signs differ
def membrane_height(poses,curv_x,curv_y):
	return arc_height(poses[...,0],arc_height(poses[...,1],poses[...,2],curv_y),curv_x)

def position_pointv2(in_depth,zdir,xydir,poses):
	ep = rot_ep
	zdir /= jnp.linalg.norm(zdir)
	
	
	direc1 = jnp.cross(zdir,jnp.array([0.0,0.0,1.0]))
	ang1 = ep*jnp.dot(zdir,jnp.array([0.0,0.0,1.0]))
	
	rot1qi = jnp.array([ang1+1,direc1[0],direc1[1],direc1[2]])
	rot1qi /= jnp.linalg.norm(rot1qi)
	rot1q = qcong_jit(rot1qi)
	
	
	
	xydir_cor = jnp.array([xydir[0],xydir[1],0.0])
	xydir_cor /= jnp.linalg.norm(xydir_cor)
	
	xycqp = jnp.array([0.0,xydir_cor[0],xydir_cor[1],xydir_cor[2]])
	xycrot_qp = qmul_jit(rot1q,qmul_jit(xycqp,rot1qi))
	xycrot_p = xycrot_qp[1:]
	
	xyqp = jnp.array([0.0,0.0,-1.0,0.0])
	xyrot_qp = qmul_jit(rot1q,qmul_jit(xyqp,rot1qi))
	xyrot_p = xyrot_qp[1:]
	
	direc2 = jnp.cross(xyrot_p,xycrot_p)
	ang2 = ep*jnp.dot(xyrot_p,xycrot_p)
	
	rot2q = jnp.array([ang2+1,direc2[0],direc2[1],direc2[2]])
	rot2q /= jnp.linalg.norm(rot2q)
	rot2qi = qcong_jit(rot2q)
	
	
	rotated_poses = poses.copy()
	
	@jax.vmap
	def postion_fun_1(ind):
		p_to_rot = ind
		qp = jnp.array([0,p_to_rot[0],p_to_rot[1],p_to_rot[2]])
		rot_qp1 = qmul_jit(rot1q,qmul_jit(qp,rot1qi))
		rot_qp = qmul_jit(rot2q,qmul_jit(rot_qp1,rot2qi))
		rot_p = rot_qp[1:]
		return rot_p
	rotated_poses = postion_fun_1(rotated_poses)#jax.lax.scan(postion_fun_1,0,jnp.arange(poses.shape[0]))
	rotated_poses = rotated_poses.at[:,2].set(rotated_poses[:,2]-in_depth)
	
	return rotated_poses
_position_point_jit = jax.jit(_position_point)
_position_pointv2_jit = jax.jit(position_pointv2)

#Both rotations act on each row of poses separately. Called on concrete arrays (outside a traced function) the rows
#are padded to pad_size, so the compiled program depends on the size step rather than on the exact number of beads
#or atoms of the protein, and the result comes back through the host, so taking the rows back compiles nothing
def _rows_padded(fn,in_depth,a,b,poses):
	if any(isinstance(v,jax.core.Tracer) for v in (in_depth,a,b,poses)) or np.ndim(poses) != 2 or np.shape(poses)[0] <= 16:
		return fn(in_depth,a,b,poses)
	poses = np.asarray(poses)
	n = poses.shape[0]
	padded = np.zeros((pad_size(n),poses.shape[1]),dtype=poses.dtype)
	padded[:n] = poses
	#The same argument types every time (a Python 0 and a float32 angle would otherwise be separate programs)
	in_depth,a,b = (jnp.asarray(np.asarray(v,dtype=poses.dtype)) for v in (in_depth,a,b))
	return jnp.asarray(np.asarray(fn(in_depth,a,b,jnp.asarray(padded)))[:n])

def position_point_jit(in_depth,ang1,ang2,poses):
	return _rows_padded(_position_point_jit,in_depth,ang1,ang2,poses)

def position_pointv2_jit(in_depth,zdir,xydir,poses):
	return _rows_padded(_position_pointv2_jit,in_depth,zdir,xydir,poses)

#Rotates every free direction of every surface bead (spheres, shape (beads, directions, 3)) in one call
def rotate_spheres(in_depth,ang1,ang2,spheres):
	shape = np.shape(spheres)
	return position_point_jit(in_depth,ang1,ang2,jnp.reshape(jnp.asarray(spheres),(-1,3)) if isinstance(spheres,jax.core.Tracer) else np.reshape(np.asarray(spheres),(-1,3))).reshape(shape)

#A function that returns an array of points on a sphere using a fibbonacci spiral lattice
def create_sph_grid(bsize):
	sgrid = jnp.zeros((bsize,2))
	gr = (1+jnp.sqrt(5))/2
	def ball_fun_3(sgrid,ind):
		phi = jnp.arccos(1-2*(ind+0.5)/(bsize*2))
		theta = jnp.pi*(ind+0.5)*(gr)*2
		def norm_fun_1(theta):
			theta = theta - 2*jnp.pi
			return theta
		def norm_cond_1(theta):
			return theta > jnp.pi*2
		
		def norm_fun_2(theta):
			theta = theta + 2*jnp.pi
			return theta
		def norm_cond_2(theta):
			return theta < 0
			
		theta = jax.lax.while_loop(norm_cond_1,norm_fun_1,theta)
		theta = jax.lax.while_loop(norm_cond_2,norm_fun_2,theta)
		sgrid = sgrid.at[ind].set(jnp.array([phi,theta]))
		return sgrid, ind
		
	sgrid,_ = jax.lax.scan(ball_fun_3,sgrid,np.arange(bsize))
	return sgrid
	
#Starting angles (as in create_sph_grid) that put the membrane normal along the protein's long axis (-dm, unless -la
#off): the first principal axis of the surface beads. A complex spanning the periplasm between two membranes sits with
#it close to the normal, which a spiral grid of -ng starts may not come near. The angles are found
#by searching a fine grid through the same functions the minimiser uses, so they follow its conventions exactly.
def long_axis_angs(poses,fine=96):
	p = np.asarray(poses,dtype=float)
	p = p-p.mean(axis=0)
	evals,evecs = np.linalg.eigh(p.T@p)
	elongation = float(np.sqrt(evals[-1]/max(evals[-2],1e-9)))
	angs,miss = direction_angs(evecs[:,-1:].T,fine)
	return angs,elongation,miss[0]

#Starting angles for each membrane normal (either way up, or signed: pointing from the inner membrane to the outer) in
#the protein's frame, and how far each start is from it in degrees
def direction_angs(normals,fine=96,signed=False):
	phis,thetas = np.meshgrid(np.linspace(0,np.pi,fine),np.linspace(0,2*np.pi,2*fine,endpoint=False),indexing="ij")
	grid = jnp.asarray(np.column_stack([phis.ravel(),thetas.ravel()]))
	def normal(a):
		zdir = position_point_jit(0,a[1],a[0],jnp.array([[0.0,0.0,1.0]]))[0]
		xydir = position_point_jit(0,a[1],0.0,jnp.array([[0.0,-1.0,0.0]]))[0,:2]
		basis = position_pointv2(0,zdir,xydir,jnp.eye(3))
		#Membrane normal (z after positioning) in the protein's frame
		n = basis[:,2]
		return n/jnp.linalg.norm(n)
	fit = np.asarray(jax.vmap(normal)(grid))@np.asarray(normals,dtype=float).T
	fit = fit if signed else np.abs(fit)
	best = np.argmax(fit,axis=0)
	return np.asarray(grid)[best],np.degrees(np.arccos(np.minimum(1.0,fit[best,np.arange(len(best))])))

#The file's backbone, taken from its own positions (before, less offset) to those MemPrO holds (after)
def backbone_in_frame(fn,offset,before,after):
	xyz,names = two_membranes.read_backbone(fn)
	if len(xyz) == 0:
		return xyz,names
	centre = before.mean(axis=0)
	u,_,vt = np.linalg.svd((before-centre).T@(after-after.mean(axis=0)))
	rot = u@np.diag([1.0,1.0,np.sign(np.linalg.det(u@vt))])@vt
	return (xyz-offset-centre)@rot+after.mean(axis=0),names

#Starts of a -dm search from the protein's transmembrane helices and barrels (two_membranes.py): their angles, and the
#depth and half the separation of the membranes for each, and the middles of all its segments. offset, before and after take the positions in the file to
#those MemPrO minimises
def segment_starts(fn,offset,before,after):
	xyz,names = backbone_in_frame(fn,offset,before,after)
	if len(xyz) == 0:
		return np.zeros((0,2)),np.zeros((0,2)),[],(np.zeros((0,3)),np.zeros((0,3))),[]
	segments = two_membranes.middles(xyz,names)            #helices, barrels
	found = two_membranes.starts(xyz,names)
	if len(found) == 0:
		return np.zeros((0,2)),np.zeros((0,2)),[],segments,[]
	normals = np.array([n for (n,_,_),_ in found])
	#The separation MemPrO minimises is measured along the protein's z, and shrinks by the cosine of the normal's angle to it
	heights = np.array([[(inner+outer)/2,(outer-inner)/2/max(abs(n[2]),0.2)] for (n,inner,outer),_ in found])
	return direction_angs(normals,signed=True)[0],heights,[what for _,what in found],segments,np.maximum(np.abs(normals[:,2]),0.2)

#Fibonacci spiral angles, wrapped into [0, 2pi] exactly as the original while loops did (static, so done in numpy)
def _spiral_theta(bsize):
	gr = (1+np.sqrt(5))/2
	thetas = []
	for ind in range(bsize):
		theta = np.pi*(ind+0.5)*(gr)*2
		while theta > np.pi*2:
			theta = theta - 2*np.pi
		while theta < 0:
			theta = theta + 2*np.pi
		thetas.append(theta)
	return np.array(thetas)

def create_sph_grid_charg(bsize,end_ang,orad):
	#floor rather than an int cast, which overflows int32 for near-flat membranes in single precision
	bsize_true = jnp.floor(end_ang)
	ind = np.arange(bsize)
	theta = _spiral_theta(bsize)
	#phi = arccos(1-2t), but sin(phi) and cos(phi)-1 are taken directly from t: for near-flat membranes t is ~1e-9,
	#which arccos can't resolve in 32-bit floats (and its infinite slope at 1 gives NaN gradients)
	t = (ind+0.5)/(bsize_true*2)
	sin_phi = 2*jnp.sqrt(t*(1-t))
	return orad*jnp.stack([np.cos(theta)*sin_phi,np.sin(theta)*sin_phi,-2*t],axis=1)
	
#A function that returns an array of points on a disk using a fibbonacci spiral lattice
@partial(jax.jit,static_argnums=(0,1))
def create_disk_grid(bsize,rad):
	sgrid = jnp.zeros((bsize,2))
	gr = (1+jnp.sqrt(5))/2
	def ball_fun_3(sgrid,ind):
		phi = rad*jnp.sqrt((ind+1)/(bsize))
		theta = jnp.pi*(ind+0.5)*(gr)*2
		def norm_fun_1(theta):
			theta = theta - 2*jnp.pi
			return theta
		def norm_cond_1(theta):
			return theta > jnp.pi*2
		
		def norm_fun_2(theta):
			theta = theta + 2*jnp.pi
			return theta
		def norm_cond_2(theta):
			return theta < 0
			
		theta = jax.lax.while_loop(norm_cond_1,norm_fun_1,theta)
		theta = jax.lax.while_loop(norm_cond_2,norm_fun_2,theta)
		sgrid = sgrid.at[ind].set(jnp.array([phi,theta]))
		return sgrid, ind
		
	sgrid,_ = jax.lax.scan(ball_fun_3,sgrid,np.arange(bsize))
	return sgrid
	
#A function that returns an array of points on a disk using a fibbonacci spiral lattice
def create_disk_grid_charg(bsize,rad):
	phi = rad*np.sqrt((np.arange(bsize)+1)/(bsize))
	theta = _spiral_theta(bsize)
	return jnp.array(np.stack([phi*np.cos(theta),phi*np.sin(theta),np.zeros(bsize)],axis=1))

#The martini file is read once rather than for every bead pair
@lru_cache(maxsize=None)
def read_martini_lines(martini_file):
	with open(martini_file,"r") as mfile:
		return tuple(mfile.readlines())

#Index of the first line starting with each 12-character "%6s%6s" bead pair, as in [ nonbond_params ]
@lru_cache(maxsize=None)
def martini_pair_index(martini_file):
	index = {}
	for i,line in enumerate(read_martini_lines(martini_file)):
		index.setdefault(line[:12],i)
	return index

#A function that reads a Martini file to get interaction strengths (memoised: each pair is looked up once per run)
#Pairs are found through martini_pair_index (one pass over the file); any pair not found at the start of a line
#falls back to the original search for the first line containing it
@lru_cache(maxsize=None)
def get_int_strength(bead_1,bead_2,martini_file):
	if(bead_2 == "GHOST"):
		return 0
	string = " "*(6-len(bead_1))+bead_1+" "*(6-len(bead_2))+bead_2
	string2 = " "*(6-len(bead_2))+bead_2+" "*(6-len(bead_1))+bead_1
	content = read_martini_lines(martini_file)
	index = martini_pair_index(martini_file)
	found = [index[s] for s in (string,string2) if s in index]
	if found:
		return -float(content[min(found)][32:45])
	for i,line in enumerate(content):
		if(string in line or string2 in line):
			return -float(line[32:45])
			
def get_mem_def(martini_file):
	#We use interactions strengths from martini using a POPE(Q4p)/POPG(P4)/POPC(Q1)? lipid as a template
	W_B_mins = jnp.array([get_int_strength("W",list(Beadtype.keys())[i],martini_file) for i in range(len(Beadtype.keys()))])
	LH1_B_mins = jnp.array([get_int_strength("P4",list(Beadtype.keys())[i],martini_file) for i in range(len(Beadtype.keys()))])
	LH2_B_mins = jnp.array([get_int_strength("Q5",list(Beadtype.keys())[i],martini_file) for i in range(len(Beadtype.keys()))])
	LH3_B_mins = jnp.array([get_int_strength("SN4a",list(Beadtype.keys())[i],martini_file) for i in range(len(Beadtype.keys()))])
	LH4_B_mins = jnp.array([get_int_strength("N4a",list(Beadtype.keys())[i],martini_file) for i in range(len(Beadtype.keys()))])
	LT1_B_mins = jnp.array([get_int_strength("C1",list(Beadtype.keys())[i],martini_file) for i in range(len(Beadtype.keys()))])
	LT2_B_mins = jnp.array([get_int_strength("C4h",list(Beadtype.keys())[i],martini_file) for i in range(len(Beadtype.keys()))])
	Charge_B_mins =jnp.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,-1,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],dtype="float64")
															   # #
	return (W_B_mins,LH1_B_mins,LH2_B_mins,LH3_B_mins,LH4_B_mins,LT1_B_mins,LT2_B_mins,Charge_B_mins)	

#Plotting some graphs of local minima. This is more complex than a simple plot as
#The information is on a spiral lattice.
def create_graphs(orient_dir,col_grid,pot_grid,angs,resa):
	graph_mesh_cols = jnp.zeros((resa,resa,4))
	graph_mesh_vals = jnp.zeros((resa,resa,2))
	
	
	def get_ind(resa,angs):
		ang1 = angs[0]
		ang2 = angs[1]
		ind1 = resa*ang1/(jnp.pi/2)
		ind2 = resa*ang2/(2*jnp.pi)
		ind1 = jnp.floor(ind1)
		ind2 = jnp.floor(ind2)
		ind1 = jnp.array(ind1,dtype=int)
		ind2 = jnp.array(ind2,dtype=int)
		return ind1,ind2
	def set_vals(graph_mesh,vals,leng):
		graph_mesh = graph_mesh.at[:,:,-1].set(1e-5)
		def set_vals_fun_1(graph_mesh,ind):
			ind1,ind2 = get_ind(resa,angs[ind])
			graph_mesh = graph_mesh.at[ind1,ind2,:-1].set(graph_mesh[ind1,ind2,:-1]+vals[ind])
			graph_mesh = graph_mesh.at[ind1,ind2,-1].set(graph_mesh[ind1,ind2,-1]+1)
			return graph_mesh,ind
		graph_mesh,_ = jax.lax.scan(set_vals_fun_1,graph_mesh,jnp.arange(angs.shape[0]))
		def div_fun_1(d_graph_mesh,ind):
			def div_fun_2(ind_fix,ind):
				divided = graph_mesh[ind_fix,ind,:-1]/(graph_mesh[ind_fix,ind,-1]+1e-9)
				def empty(divided):
					return jnp.zeros(leng)#TODO add  nan
				def not_empty(divided):
					return divided
				divided = jax.lax.cond(graph_mesh[ind_fix,ind,-1] > 0.5, not_empty,empty,divided)
				return ind_fix,divided
			_,row = jax.lax.scan(div_fun_2,ind,jnp.arange(resa))
			d_graph_mesh = d_graph_mesh.at[ind].set(row)
			return d_graph_mesh,ind
		
		final_mesh,_ = jax.lax.scan(div_fun_1,jnp.zeros((resa,resa,leng)),jnp.arange(resa))
		return final_mesh
	graph_mesh_cols = set_vals(graph_mesh_cols,col_grid,3)
	graph_mesh_vals = set_vals(graph_mesh_vals,pot_grid,1)
	plt.imshow(np.array(graph_mesh_cols),extent=[0,jnp.pi*2,0,jnp.pi/2],aspect=4)
	plt.xlabel("Theta")
	plt.ylabel("Phi")
	plt.title("Orientation of minima given starting position (z,theta,phi)")
	plt.tight_layout()
	plt.savefig(orient_dir+"local_minima_orientation.png")
	plt.imshow(graph_mesh_vals,extent=[0,jnp.pi*2,0,jnp.pi/2],aspect=4)
	plt.xlabel("Theta")
	plt.ylabel("Phi")
	plt.title("Relative potential energy of minima given starting position (z,theta,phi)")
	plt.tight_layout()
	plt.savefig(orient_dir+"local_minima_potential.png")
	plt.clf()
	
# Converts three-letter codes to one-letter codes for transmembrane residue output.
def three2one(s):
	if(s == "ALA"):
		return "A"
	elif(s == "ARG"):
		return "R"
	elif(s=="LYS"):
		return "K"
	elif(s == "ASN"):
		return "N"
	elif(s == "ASP"):
		return "D"
	elif(s == "CYS"):
		return "C"
	elif(s == "GLU"):
		return "E"
	elif(s == "GLN"):
		return "Q"
	elif(s == "GLY"):
		return "G"
	elif(s == "HIS"):
		return "H"
	elif(s == "ILE"):
		return "I"
	elif(s == "LEU"):
		return "L"
	elif(s == "MET"):
		return "M"
	elif(s == "PHE"):
		return "F"
	elif(s == "PRO"):
		return "P"
	elif(s == "SER"):
		return "S"
	elif(s == "THR"):
		return "T"
	elif(s == "TRP"):
		return "W"
	elif(s == "TYR"):
		return "Y"
	elif(s == "VAL"):
		return "V"
	else:
		return "X"
	
#formatting function	
def form(val):
	new_val = np.format_float_positional(val,precision=3)
	return new_val

def shifted_cos_cutoff(x,deg):
	ret_val = 0.5*(1.0+jnp.cos(jnp.pi*x/deg))
	def lzero(ret_val):
		return 1.0
	def gzero(ret_val):
		return ret_val
		
	ret_val = jax.lax.cond(x<0,lzero,gzero,ret_val)
	
	def gone(ret_val):
		return 0.0
	def lone(ret_val):
		return ret_val
		
	ret_val = jax.lax.cond(x>deg,gone,lone,ret_val)
	return ret_val


def pts_around(pointsA,points,rng):
	hitpts = jnp.zeros(points.shape[0],dtype=int)
	def a1fun(hitpts,ind):
		ind_fix=ind
		def a2fun(hitpts,ind):
			def in_range(hitpts):
				hitpts = hitpts.at[ind_fix].set(1)
				return hitpts
			def nin_range(hitpts):
				return hitpts
			hitpts = jax.lax.cond(jnp.linalg.norm(points[ind_fix]-pointsA[ind])<rng,in_range,nin_range,hitpts)
			return hitpts,ind
		hitpts,_=jax.lax.scan(a2fun,hitpts,jnp.arange(pointsA.shape[0]))
		return hitpts,ind
	hitpts,_=jax.lax.scan(a1fun,hitpts,jnp.arange(points.shape[0]))
	return hitpts

#Surface finding kernels (PDB_helper.get_surface), compiled once per size step of the padded beads
def _fire_point(fpoint,direc,points,hit_points):
	rad = 7
	direc = direc/jnp.linalg.norm(direc)
	@jax.vmap
	def fp3_fun(ind):
		pdir = points[ind]-fpoint
		dist = jnp.abs(jnp.dot(pdir,direc))
		side_dist = jnp.abs(jnp.power(jnp.linalg.norm(pdir),2)-dist*dist)
		test_val1 = rad*rad-side_dist
		distance = dist-jnp.sqrt(test_val1)
		return distance
	shard_nn = jax.lax.with_sharding_constraint(jnp.arange(points.shape[0]),sharding0)
	disters = fp3_fun(shard_nn)
	inder = jnp.nanargmin(disters)
	hit_points = hit_points.at[inder].set(hit_points[inder]+1)
	return hit_points

@partial(jax.jit,static_argnums=0)
def fire_n_points(nn,fpoints,direcs,points,hit_points):
	nps = points.shape[0]
	@jax.vmap
	def fnp(ind):
		ret_points = jax.lax.with_sharding_constraint(jnp.zeros(nps,dtype=hit_points.dtype),sharding0)
		ret_points = _fire_point(fpoints[ind],direcs[ind],points,ret_points)
		return ret_points
	shard_nn = jax.lax.with_sharding_constraint(jnp.arange(nn),sharding0)
	ret_points = fnp(shard_nn)
	hit_points = hit_points.at[:,0].set( hit_points[:,0]+ jnp.sum(ret_points,axis=0))
	return hit_points

#The normal at a bead points away from the mean of all (real) beads within 32 A (beads processed in batches to bound memory)
@jax.jit
def surface_normals(poses,valid):
	def normal_fun_2(ind):
		near = (jnp.linalg.norm(poses-poses[ind],axis=1)<32)*valid
		normal = jnp.sum(jnp.where(near[:,None],poses[ind]-poses,0.0),axis=0)/jnp.sum(near)
		normal = normal/jnp.linalg.norm(normal)
		return normal
	return jax.lax.map(normal_fun_2,jnp.arange(poses.shape[0]),batch_size=256)

#Flags the free directions of each surface bead: a direction is free if no bead lies within 4 A of the point 4 A
#out along the normal plus that direction
@jax.jit
def free_directions(poses,normals,surface,ball):
	def sphere_fun_3(ind):
		test_points = poses[ind]+normals[ind]*4+ball
		dists = jnp.linalg.norm(test_points[:,None,:]-poses[None,:,:],axis=2)
		on_surf_ball = jnp.all(jnp.logical_not(dists<4),axis=1).astype(int)
		return on_surf_ball*surface[ind]
	return jax.lax.map(sphere_fun_3,jnp.arange(poses.shape[0]),batch_size=32)

#Sizes the surface is padded to (MemBrain.set_padded_surface): steps of about 25% from 64 beads, in multiples of 16,
#so a protein costs at most a quarter more than unpadded and one compiled program serves every protein in a step.
#MEMPRO_PAD=0 turns padding off (each protein then compiles for its own size)
def pad_size(n):
	if os.environ.get("MEMPRO_PAD","1") in ["","0"]:
		return n
	size = 64
	while size < n:
		size = int(np.ceil(size*1.25/16))*16
	return size

#Settings in a pytree's aux_data must hash and compare by value
def _hashable(v):
	if isinstance(v,(bool,int,float,str,type(None))):
		return v
	if isinstance(v,(np.generic,)) or (hasattr(v,"shape") and np.ndim(v) == 0):
		return np.asarray(v).item()
	if isinstance(v,(list,tuple)):
		return tuple(_hashable(x) for x in v)
	raise TypeError("MemBrain setting is not hashable: "+repr(type(v)))

def pad_num(arrays):
	pos_num = arrays.shape[0]
	no_per_cpu = (pos_num-1)//no_cpu
	no_per_cpu += 1
	new_num = no_per_cpu*no_cpu
	return new_num
	
	
def SphereGridN(den,end_ang,orad):
	grid_points = []
	direcs = []
	frden = int(orad*den*2*(end_ang)/np.pi)+1
	rings = np.linspace(0,end_ang,frden)
	for xr,r in enumerate(rings):
		rad = np.sin(r)*orad
		rden = int(rad*den)
		new_ring = np.linspace(0,np.pi*2,4*rden+2)[:-1]
		rrand = np.random.rand()
		for nr in new_ring:
			ang1 = xr*rrand+nr
			grid_points.append([np.cos(ang1)*rad,np.sin(ang1)*rad,orad-orad*np.cos(r)])
			direcs.append([np.cos(ang1)*np.sin(r),np.sin(ang1)*np.sin(r),np.cos(r)])

	return np.array(grid_points),np.array(direcs)

#Points on the midplane of a membrane with a curvature along x and one along y (membrane_height), out to rad from the
#z axis, and its normals there. A quarter turn either way at most
def torus_patch(den,rad,curv_x,curv_y):
	reach = [min(1.6*rad,0.5*np.pi/max(abs(c),1e-9)) for c in (curv_x,curv_y)]
	step = 0.5*np.pi/den
	u,v = np.meshgrid(*[np.linspace(-r,r,2*int(np.ceil(r/step))+1) for r in reach],indexing="ij")
	u,v = u.ravel(),v.ravel()
	def circle(s,curv):
		return (s,np.zeros_like(s)) if abs(curv) < 1e-9 else (np.sin(curv*s)/curv,(np.cos(curv*s)-1)/curv)
	x,h = circle(u,curv_x)
	y,z = circle(v,curv_y)
	n_y,n_z = np.sin(curv_y*v),np.cos(curv_y*v)
	xyz = np.stack((x,y+h*n_y,z+h*n_z),axis=1)
	n_u = np.cos(curv_x*u)
	norms = np.stack((np.sin(curv_x*u),n_u*n_y,n_u*n_z),axis=1)
	near = np.hypot(xyz[:,0],xyz[:,1]) <= rad
	return xyz[near],norms[near]

def DiskGrid(den,orad):
	grid_points = []
	direcs = []
	frden = int(den*2*(orad)/np.pi)
	rings = np.linspace(0,orad,frden)
	for xr,r in enumerate(rings[1:]):
		rad = r
		rden = int(rad*den)+1
		new_ring = np.linspace(0,np.pi*2,4*rden)[:-1]
		rrand = np.random.rand()
		for nr in new_ring:
			ang1 = xr*rrand+nr
			grid_points.append([np.cos(ang1)*rad,np.sin(ang1)*rad,0])
			direcs.append([0,0,1])
	return np.array(grid_points),np.array(direcs)
	
def check_for_nan(val,pnum):
	def isnanj():
		return 1
		jax.debug.print("Nan Check {x}",x=pnum)
	def isnnanj():
		return 0
	return jax.lax.cond(jnp.isnan(val),isnanj,isnnanj)
	
	
	
def get_box_slice(points,p,r):
	indices = np.arange(points.shape[0])
	islice = indices[points[:,0]>p[0]-r[0]]
	pslice = points[points[:,0]>p[0]-r[0]]
	islice = islice[pslice[:,0]<p[0]+r[0]]
	pslice = pslice[pslice[:,0]<p[0]+r[0]]
	islice = islice[pslice[:,1]>p[1]-r[1]]
	pslice = pslice[pslice[:,1]>p[1]-r[1]]
	islice = islice[pslice[:,1]<p[1]+r[1]]
	pslice = pslice[pslice[:,1]<p[1]+r[1]]
	islice = islice[pslice[:,2]>p[2]-r[2]]
	pslice = pslice[pslice[:,2]>p[2]-r[2]]
	islice = islice[pslice[:,2]<p[2]+r[2]]
	pslice = pslice[pslice[:,2]<p[2]+r[2]]
	return pslice,islice
	
def get_binned_points(points,rad):
	binned_points = np.zeros((points.shape[0],points.shape[0]),dtype=int)
	max_in_rad = 0	
	for i,p in enumerate(points):
		_,box = get_box_slice(points,p,[rad,rad,rad])
		binned_points[i][:box.shape[0]] = box
		binned_points[i][box.shape[0]:]=box[-1]
		if(box.shape[0] > max_in_rad):
			max_in_rad = box.shape[0]
	return binned_points[:,:max_in_rad],max_in_rad   


@jax.jit
def get_sph_circ(grid,cen,angle):
	n = 20
	dx = jnp.pi/n
	dy = jnp.pi/n
	xs = jnp.linspace(0,2*jnp.pi-dx,2*n)+dx/2
	ys = jnp.linspace(0,jnp.pi-dy,n)+dy/2
	dist = jnp.arccos(jnp.cos(cen[0])*jnp.cos(xs)[:,None]+jnp.sin(cen[0])*jnp.sin(xs)[:,None]*jnp.cos(cen[1]-ys)[None,:])
	cell_area = dx*(jnp.cos(ys-dy/2)-jnp.cos(ys+dy/2))
	return jnp.where(dist<angle,jnp.broadcast_to(cell_area[None,:],grid.shape),grid)
	
def add_Reses(Res, Resitp):
    current_res_no = len(Reses)
    current_beadtype_no = len(Beadtype)
    current_bead_no = len(Beads)

    Reses[Res] = current_res_no

    with open(Resitp, "r") as itpfile:
        itp_lines = itpfile.readlines()

    restobead_add = []

    for iline in itp_lines:
        iline = iline.strip()

        # Skip comments and empty lines
        if not iline or iline.startswith(";"):
            continue

        sline = iline.split()

        # Require a valid [ atoms ] line
        if len(sline) >= 7 and sline[3] == Res:
            bt = sline[1]     # bead type
            bead = sline[4]   # bead/atom name

            restobead_add.append(bt)

            # Add bead if new
            if bead not in Beads:
                Beads[bead] = current_bead_no
                current_bead_no += 1

            # Add bead type if new
            if bt not in Beadtype:
                Beadtype[bt] = current_beadtype_no
                current_beadtype_no += 1

    if len(restobead_add) == 0:
        # Without bead types the residue cannot be placed, and load_cg_pdb would fail with an IndexError
        print("ERROR: Additional residue "+Res+" has no [ atoms ] entries in "+Resitp+". Add its definition to this itp (-res_itp).")
        sys.exit(1)

    ResToBead.append(restobead_add)

    
def add_AtomToBeads(fn):
	bead_contents = []
	bead_names = []
	beads = []
	first_bead = True
	lfile = open(os.path.join(fn),"r")
	content = lfile.read()
	lfile.close()
	content = content.split("\n")
	for c in content:
		if("[" not in c and c[:4]=="ATOM"):	
			bead = c[12:17].strip()
			beads.append(bead)
		else:
			bead_names.append(c[1:-1])
			if first_bead:
				first_bead = False
			else:
				bead_contents.append(beads)
				beads = []
	bead_contents.append(beads)
	AtomsToBead.append(bead_contents)
	return bead_names,bead_contents




import sys
import argparse

#-sl: keeps the best orientation only. work_dir holds a full set of output; out_dir gets oriented.pdb (rank 1, headed by
#its info file as REMARK lines, which mempro-topology and MemPrOD read the membrane from), CG_System/ if one was built
#(-bd) and Topology/ if asked for (-topo). work_dir is then removed
def write_streamlined(work_dir,out_dir):
	rank_dir = work_dir+"Rank_1/"
	with open(out_dir+"oriented.pdb","w") as out:
		for line in open(work_dir+"orientation.txt"):
			if(line.startswith("Generated by command:")):
				out.write("REMARK MemPrO "+line.strip()+"\n")
		for line in open(rank_dir+"info_rank_1.txt"):
			#The residues in the membrane follow: two lines as long as the protein
			if(line.startswith("Transmembrane residues")):
				break
			out.write("REMARK MemPrO "+line.strip()+"\n")
		for line in open(rank_dir+"oriented_rank_1.pdb"):
			out.write(line)
		out.write("END\n")
	for name,new_name in (("CG_System_rank_1","CG_System"),("Topology","Topology")):
		if(os.path.exists(rank_dir+name)):
			if(os.path.exists(out_dir+new_name)):
				shutil.rmtree(out_dir+new_name)
			shutil.move(rank_dir+name,out_dir+new_name)
			print(new_name+" moved to "+out_dir+new_name)
	shutil.rmtree(work_dir)
	print("Best orientation written to "+out_dir+"oriented.pdb")

#With whole, the axis that most of the protein shares, found from every group of alike chains (a c-ring's own axis is not
#that of the ATP synthase), and also the fraction of the residues it relates
def detect_symmetry_axis(path,whole=False):
	from difflib import SequenceMatcher
	from itertools import combinations

	chains = {}
	with open(path) as fh:
		for line in fh:
			if line.startswith("ENDMDL"):
				break
			if not line.startswith("ATOM  ") or len(line) < 54 or line[16] not in " A":
				continue
			atom = line[12:16].strip()
			if atom not in ("CA","BB"):
				continue
			chain = line[21].strip() or "_"
			key = (line[22:26].strip(),line[26].strip())
			try:
				point = np.array([float(line[i:i+8]) for i in (30,38,46)])
			except ValueError:
				continue
			entry = chains.setdefault(chain,{"CA":{},"BB":{}})
			entry[atom].setdefault(key,(line[17:20].strip(),point))

	points = {chain:(entry["CA"] if len(entry["CA"]) >= 20 else entry["BB"])
		for chain,entry in chains.items()}
	points = {chain:data for chain,data in points.items() if len(data) >= 20}
	if len(points) < 2:
		raise ValueError("need at least two protein chains with 20 or more matching CA or BB positions to detect symmetry")

	#Matching residues of two chains: by number or, where the numbers disagree (chains renumbered from 1 that start at
	#different residues), by aligning their sequences
	def matching(a,b):
		enough = lambda pairs: len(pairs) >= 20 and len(pairs)/min(len(points[a]),len(points[b])) >= 0.75
		pairs = [(key,key) for key in points[a].keys() & points[b].keys()
			if points[a][key][0] == points[b][key][0]]
		if not enough(pairs):
			keys = list(points[a]),list(points[b])
			blocks = SequenceMatcher(None,*([points[c][key][0] for key in ks] for c,ks in zip((a,b),keys)),autojunk=False).get_matching_blocks()
			pairs = [(keys[0][m.a+i],keys[1][m.b+i]) for m in blocks if m.size >= 5 for i in range(m.size)]
		return pairs if enough(pairs) else None

	fits = {}
	names = list(points)
	for a,b in combinations(names,2):
		common = matching(a,b)
		if common is None:
			continue
		p = np.array([points[a][key][1] for key,_ in common])
		q = np.array([points[b][key][1] for _,key in common])
		pc,qc = p.mean(axis=0),q.mean(axis=0)
		u,_,vt = np.linalg.svd((p-pc).T@(q-qc))
		rot = u@np.diag([1.0,1.0,np.linalg.det(u@vt)])@vt
		trans = qc-pc@rot
		rmsd = float(np.sqrt(np.mean(np.sum((p@rot+trans-q)**2,axis=1))))
		if rmsd <= 3.0:
			fits[(a,b)] = (rot,trans,rmsd)

	# Find connected groups of matching subunits, allowing unrelated chains in the same PDB.
	components = []
	unseen = set(names)
	while unseen:
		root = unseen.pop()
		component,stack = {root},[root]
		while stack:
			current = stack.pop()
			for other in list(unseen):
				if (current,other) in fits or (other,current) in fits:
					unseen.remove(other)
					component.add(other)
					stack.append(other)
		components.append(component)

	if whole:
		from scipy.spatial import cKDTree
		every = np.array([point for entry in chains.values() for _,point in max(entry.values(),key=len).values()])
	found = []
	for component in sorted(components,key=len,reverse=True):
		if len(component) < 2:
			continue
		# A matching pair is related either by a rotation about the symmetry axis (no shift along it) or, along a
		# filament, by a translation (no rotation). Translations carry no axis and are left out, so in an antiparallel
		# double filament (MreB) the axis comes from the twofold relating the two strands.
		rotations = []
		for (a,b),(rot,trans,rmsd) in fits.items():
			if a not in component or b not in component:
				continue
			angle = float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1.0,1.0))))
			if angle < 5.0:
				continue
			values,vectors = np.linalg.eig(rot.T)
			axis = np.real(vectors[:,np.argmin(np.abs(values-1.0))])
			axis /= np.linalg.norm(axis)
			axial_shift = abs(float(np.dot(trans,axis)))
			if axial_shift > 3.0:
				continue
			rotations.append((a,b,angle,axis,max(0.01,1.0/(rmsd+0.1)**2)))
		# every chain must be related to another by one of these rotations
		if not rotations or {chain for a,b,*_ in rotations for chain in (a,b)} != component:
			continue
		# the order is the smallest n for which every rotation is a whole number of 360/n steps (not the number of
		# chains, which overcounts a filament: an antiparallel 3+3 filament is C2, not C6)
		order = None
		for n in range(2,len(component)+1):
			step = 360.0/n
			tolerance = max(3.0,min(25.0,step/4))
			if all(1 <= round(angle/step) < n and abs(angle-round(angle/step)*step) <= tolerance
					for _,_,angle,_,_ in rotations):
				order = n
				break
		if order is None:
			continue
		axes = [axis for _,_,_,axis,_ in rotations]
		weights = [weight for *_,weight in rotations]
		matrix = sum(weight*np.outer(axis,axis) for axis,weight in zip(axes,weights))
		_,vectors = np.linalg.eigh(matrix)
		axis = vectors[:,-1]
		axis /= np.linalg.norm(axis)
		axis_errors = [np.degrees(np.arccos(np.clip(abs(np.dot(axis,a)),0.0,1.0))) for a in axes]
		if max(axis_errors) > 20.0:
			continue
		if axis[np.argmax(np.abs(axis))] < 0:
			axis = -axis
		rmsd = float(np.average([fits[pair][2] for pair in fits
			if pair[0] in component and pair[1] in component]))
		if not whole:
			return axis,order,rmsd
		#The part of the whole that one step about the axis brings onto itself, whichever chains it is in
		a,b,*_ = min(rotations,key=lambda r: (round(abs(r[2]-360.0/order)/5),fits[r[0],r[1]][2]))
		rot,trans,_ = fits[a,b]
		onto = [np.mean(cKDTree(every).query(moved)[0] < 1.5) for moved in (every@rot+trans,(every-trans)@rot.T)]
		found.append((axis,order,rmsd,sum(len(points[chain]) for chain in component),float(max(onto))))

	if found:
		#Groups of different chains that share an axis (the alpha and beta subunits of a dimer) count together
		shared = lambda f: sum(g[3] for g in found if g[1] == f[1] and abs(np.dot(f[0],g[0])) > np.cos(np.radians(10)))
		part = lambda f: max(shared(f)/len(every),f[4])
		best = max(found,key=part)
		return best[0],best[1],best[2],part(best)
	if fits:
		raise ValueError("matching chains were found, but their rotations do not support a consistent cyclic symmetry axis")
	raise ValueError("no sufficiently similar multi-chain assembly was found for symmetry detection")

def main():
	import importlib.resources
	try:
		_pkg_files = importlib.resources.files("mempro")
		_default_itp    = str(_pkg_files.joinpath("martini_v3.itp"))
		_default_insane = str(_pkg_files.joinpath("Insane4MemPrO.py"))
	except (ModuleNotFoundError, TypeError):
		_here = os.path.dirname(os.path.abspath(__file__))
		_default_itp    = os.path.join(_here, "martini_v3.itp")
		_default_insane = os.path.join(_here, "Insane4MemPrO.py")

	warnings.filterwarnings('ignore')
	os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"

	#Reading command line args
	parser = argparse.ArgumentParser(prog="MemPrO",description="Orients a protein in a membrane. Currently only for E-coli membranes, but this will change in future updates.")
	parser.add_argument("-f", "--file_name",help = "Input file name (.pdb, .gro or .cif/.mmcif)")
	parser.add_argument("-o","--output",help="Name of the output directory (Default: Orient)")
	parser.add_argument("-ni","--iters",help="Number of minimisation iterations (Default: 150)")
	parser.set_defaults(iters=150)
	parser.add_argument("-ng","--grid_size",help="Number of starting configurations (Default: 36)")
	parser.set_defaults(grid_size=36)
	parser.add_argument("-nc","--num_cpus",help="Number of CPU cores to use (Default: performance cores on macOS, otherwise all available)",type=int)
	parser.set_defaults(num_cpus=None)
	parser.add_argument("-dev","--device",help="Device to run on: auto (GPU if available, otherwise CPU), cpu or gpu (Default: auto)",choices=["auto","cpu","gpu"])
	parser.set_defaults(device="auto")
	parser.add_argument("-sp","--single_precision",action="store_true",help="Use 32-bit floats instead of 64-bit. Much faster on consumer GPUs (which have little 64-bit throughput) at some cost in precision")
	parser.set_defaults(single_precision=False)
	parser.add_argument("-dm","--dual_membrane",action="store_true",help="Toggle dual membrane orientation")
	parser.set_defaults(dual_membrane=False)
	parser.add_argument("-pg","--predict_pg_layer",action="store_true",help="Toggle peptidogylcan call wall prediction")
	parser.set_defaults(predict_pg_layer=False)
	parser.add_argument("-pg_guess","--pg_layer_guess",help="Inputs a guess for the position of the PG layer.")
	parser.set_defaults(pg_layer_guess=-1)
	parser.add_argument("-pr","--peripheral",action="store_true",help="Toggle peripheral (or close to) orientation")
	parser.set_defaults(peripheral=False)
	parser.add_argument("-w","--use_weights",action="store_true",help="Toggle use of b-factors to weight orientation")
	parser.set_defaults(use_weights=False)
	parser.add_argument("-c","--curvature",action="store_true",help="Toggle curvature minimisation.")
	parser.set_defaults(curvature=False)
	parser.add_argument("-cs","--curvature_shape",choices=["auto","sphere","two"],help="Shape of the membrane fitted with -c. sphere: one curvature, the same in every direction; two: one along x and another along y (a ridge where one is 0, a saddle where their signs differ); auto: flat, sphere or two, the simplest that no other clearly beats, with two only where the protein's symmetry allows it (Default: auto)")
	parser.set_defaults(curvature_shape="auto")
	parser.add_argument("-flip","--flip",action="store_true",help="Turns the protein over (180 degrees about x) after orientation, after -side.")
	parser.set_defaults(flip=False)
	parser.add_argument("-la","--long_axis",choices=["on","off"],help="With -dm, turn the protein so its long axis lies along z before the search (the membranes' starting separation is estimated along z) and add a start with the membrane normals along it (Default: on; not used without -dm)")
	parser.set_defaults(long_axis="on")
	parser.add_argument("-seg","--segments",choices=["on","off"],help="With -dm, add starts that put the protein's own transmembrane segments in the membranes: beta-barrels in the outer and hydrophobic helices in the inner, or two belts of helices in one each. Of poses with similar potentials, one with segments in both membranes is put first (Default: on; not used without -dm)")
	parser.set_defaults(segments="on")
	parser.add_argument("-side","--sidedness",choices=["auto","off"],help="Which way up the protein goes: auto puts the extracellular side up (Insane4MemPrO -u) and the cytoplasmic side (the periplasm, for outer-membrane proteins) at -z (-l), from lipid anchors and beta-barrels, or positive-inside for helical proteins; off keeps MemPrO's orientation (Default: auto)")
	parser.set_defaults(sidedness="auto")
	parser.add_argument("-uni", "--uniprot", action="append", nargs="?", const="auto",
	                    type=uniprot_side.parse_key, metavar="ACCESSION",
	                    help="Orient the whole assembly using two-sided UniProt evidence and write only oriented.pdb. Repeat for complexes. Without an accession use AF filename, mmCIF _struct_ref or PDB DBREF.")
	parser.add_argument("--uniprot-report", action="store_true", help="Also save domain evidence for the best orientation in uniprot_sidedness.json")
	parser.add_argument("--symmetry",action="store_true",help="Automatically detect a cyclic symmetry axis from matching protein chains and constrain it to the membrane normal (Default: off)")
	parser.set_defaults(symmetry=False)
	parser.add_argument("-itp","--itp_file",help="Path to force field (martini_v3.itp)")
	parser.set_defaults(itp_file=_default_itp)
	parser.add_argument("-insane","--insane_path",help="Path to Insane4MemPrO.py")
	parser.set_defaults(insane_path=PATH_TO_INSANE or _default_insane)
	parser.add_argument("-bd","--build_system",help = "Build a MD ready CG-system for ranks < n (Default: n=0)")
	parser.set_defaults(build_system=0)
	parser.add_argument("-bd_args","--build_arguments",help="Arguments to pass to insane when building system. The box is sized automatically: the extent of the protein plus 2 nm (x, y and z) on each side, and with -c as much more as the curved membrane needs to level out and for its rise. Give -x, -y and/or -z (nm) or -box here to set it yourself; any dimension not given is still sized automatically.")
	parser.set_defaults(build_arguments="")
	parser.add_argument("-sl","--streamlined",action="store_true",help="Write only the best orientation, as one file of coordinates: oriented.pdb in the output directory (the protein and the dummy membrane, with the membrane thickness and the other information of rank 1 as REMARK lines). No ranks, graphs or topology (-topo n adds Topology/); with -bd the system of the best orientation is built in CG_System/")
	parser.add_argument("-topo","--topology",help="Write the topology (arrow diagram of each chain, transmembrane helices and strands) for ranks < n; atomistic input only (Default: n=1)")
	parser.set_defaults(topology=1)
	parser.add_argument("-ch","--charge",help="Partial charge of (inner) membrane (Default: 0)")
	parser.set_defaults(charge=0)
	parser.add_argument("-ch_o","--charge_outer",help="Partial charge of outer membrane (Default: 0)")
	parser.set_defaults(charge_outer=0)
	parser.add_argument("-mt","--membrane_thickness",help="Initial thickness of (inner) membrane in Angstroms (Default: 28)")
	parser.set_defaults(membrane_thickness=28.0)
	parser.add_argument("-mt_o","--outer_membrane_thickness",help="Initial thickness of outer membrane in Angstroms (Default: 24)")
	parser.set_defaults(outer_membrane_thickness=24.0)
	parser.add_argument("-res","--additional_residues",help="Comma separated list of additional residues")
	parser.set_defaults(additional_residues="")
	parser.add_argument("-res_itp","--additional_residues_itp_file",help="Path to itp file for additional residues")
	parser.set_defaults(additional_residues_itp_file="")
	parser.add_argument("-res_cg","--residue_cg_file",help="Folder containing RES.pdb beading files")
	parser.set_defaults(residue_cg_file="")
	parser.add_argument("-mt_opt","--membrane_thickness_optimisation",action="store_true",help="Toggle membrane thickness optimisation. Cannot use with -c")
	parser.set_defaults(membrane_thickness_optimisation=False)
	parser.add_argument("-tm","--transmembrane_residues",help="Known transmembrane residues as ranges e.g. 10-40,50-60")
	parser.set_defaults(transmembrane_residues = "")
	parser.add_argument("-wb","--write_bfactors",action="store_true",help="Toggle writing potential of each bead to bfactors of output pdb.")
	parser.set_defaults(write_bfactors=False)
	parser.add_argument("-rank","--rank",help="Ranking method: auto (default), h (hits), p (potential)")
	parser.set_defaults(rank="auto")
	parser.add_argument("-seed","--seed",type=int,help="Seed for the random number generators, for reproducible runs. Results also depend on the number of devices (-nc) (Default: unseeded)")
	parser.set_defaults(seed=None)
	parser.add_argument("-batch","--batch",help="Orient many proteins in this one process (compiled programs are kept between them): a file with one protein per line, the input PDB and its working directory separated by a tab. Each protein runs as mempro -f <input> -o <directory>/Orient/ with the other options given, writing the screen output to <directory>/mempro.log and the exit code and seconds to <directory>/done.txt; proteins with a done.txt are skipped. Several processes can share one file: each protein is claimed by the first to reach it")
	parser.set_defaults(batch=None)
	args = parser.parse_args()
	if args.uniprot_report and not args.uniprot:
		parser.error("--uniprot-report requires --uniprot")
	if args.uniprot:
		args.streamlined = True
	if args.uniprot and (args.dual_membrane or args.curvature):
		parser.error("--uniprot requires a single flat membrane")

	if args.batch is not None:
		run_batch(args,sys.argv)
		return

	if args.file_name is None:
		parser.print_help()
		sys.exit(0)

	run(args,sys.argv)

#Runs -batch: every protein in the file not yet done (done.txt) or claimed by another process (claim.txt)
def run_batch(args,argv):
	import copy
	import contextlib
	import traceback
	jobs = []
	with open(args.batch) as fh:
		for line in fh:
			if line.strip():
				fn,work = line.rstrip("\n").split("\t")[:2]
				jobs.append((fn.strip(),work.strip()))
	#The command line of each protein, as if it had been run on its own
	base = []
	skip = False
	for a in argv[1:]:
		if skip:
			skip = False
			continue
		if a in ("-batch","--batch","-f","--file_name","-o","--output"):
			skip = True
			continue
		if a.startswith("--batch=") or a.startswith("--file_name=") or a.startswith("--output="):
			continue
		base.append(a)
	done_n = 0
	start = time.time()
	for fn,work in jobs:
		os.makedirs(work,exist_ok=True)
		if os.path.exists(os.path.join(work,"done.txt")):
			continue
		try:
			fd = os.open(os.path.join(work,"claim.txt"),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
		except FileExistsError:
			continue
		os.write(fd,(str(os.getpid())+"\n").encode())
		os.close(fd)
		one = copy.copy(args)
		one.batch = None
		one.file_name = os.path.abspath(fn)
		out_dir = os.path.join(os.path.abspath(work),"Orient")+"/"
		one.output = out_dir
		one_argv = [argv[0],"-f",one.file_name,"-o",out_dir]+base
		timer = time.time()
		rc = 0
		poisoned = False
		with open(os.path.join(work,"mempro.log"),"w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
			try:
				run(one,one_argv)
			except SystemExit as err:
				rc = err.code if isinstance(err.code,int) else (0 if err.code is None else 1)
			except Exception as err:
				traceback.print_exc()
				rc = 1
				#A JAX/XLA runtime error (e.g. GPU out of memory) can leave the process's device state broken, so that
				#every later protein fails at once ("Recorded commands are not empty"): stop and let a new process go on
				poisoned = type(err).__name__ in ("JaxRuntimeError","XlaRuntimeError")
			finally:
				plt.close("all")
		with open(os.path.join(work,"done.txt"),"w") as fh:
			fh.write(str(rc)+"\t"+str(np.round(time.time()-timer,1))+"\n")
		os.remove(os.path.join(work,"claim.txt"))
		done_n += 1
		print(os.path.basename(fn),"rc",rc,str(np.round(time.time()-timer,1))+" s",flush=True)
		if poisoned:
			print("Batch: JAX runtime error, exiting so a new process takes over",flush=True)
			sys.stdout.flush()
			os._exit(3)
	print("Batch: "+str(done_n)+" proteins in "+str(np.round(time.time()-start,1))+" s",flush=True)

#Orients one protein (args from the command line; argv is the command line, written to the output)
_added_residues = set()
def run(args,argv):
	#All random draws in MemPrO use NumPy's global generator
	if args.seed is not None:
		if not 0 <= args.seed < 2**32:
			print("ERROR: Could not read value of -seed. Must be an integer between 0 and 2^32-1.")
			exit()
		np.random.seed(args.seed)

	flipper = 1
	if args.flip:
		flipper = -1

	add_reses = args.additional_residues.split(",")
	if(len(add_reses) > 0):
		if(len(add_reses[0]) > 0):
			print("Using additional residues:",", ".join(add_reses))
			if args.additional_residues_itp_file == "":
				print("ERROR: Additional residue itp is required if using additional residues.")
				exit()
			if args.residue_cg_file == "":
				print("WARNING: You have not added coarse-graining information for the added residues; this will cause an error if orienting an atomistic input.")

	#Error checking user inputs
	try:
		grid_size = int(args.grid_size)
	except:
		print("ERROR: Could not read value of -ng. Must be an integer > 3.")
		exit()
	if(grid_size < 4):
		print("ERROR: Could not read value of -ng. Must be an integer > 3.")
		exit()

	if args.rank not in ["h","p","auto"]:
		print("ERROR: -rank must be either \"auto\", \"h\" or \"p\".")
		exit()

	ranker = args.rank
	if args.rank == "auto":
		ranker = "p"

	mem_data = [0,0,0,0]
	try:
		mem_data[0] = -float(args.charge)
	except:
		print("ERROR: Could not read value of -ch. Must be a float.")
		exit()

	try:
		mem_data[1] = -float(args.charge_outer)
	except:
		print("ERROR: Could not read value of -ch_o. Must be a float.")
		exit()

	try:
		mem_data[2] = float(args.membrane_thickness)
	except:
		print("ERROR: Could not read value of -mt. Must be a float > 0.")
		exit()
	if(mem_data[2] <= 0):
		print("ERROR: Could not read value of -mt. Must be a float > 0.")
		exit()

	pgl_guess = 0
	try:
		pgl_guess = float(args.pg_layer_guess)
	except:
		print("ERROR: Could not read value of -pg_guess. Must be a float")
		exit()

	try:
		mem_data[3] = float(args.outer_membrane_thickness)
	except:
		print("ERROR: Could not read value of -mt_o. Must be a float > 0.")
		exit()
	if(mem_data[3] <= 0):
		print("ERROR: Could not read value of -mt_o. Must be a float > 0.")
		exit()

	try:
		iters = int(args.iters)
	except:
		print("ERROR: Could not read value of -ni. Must be an integer >= 0.")
		exit()
	if(iters < 0):
		print("ERROR: Could not read value of -ni. Must be an integer >= 0.")
		exit()

	try:
		build_system = int(args.build_system)
	except:
		print("ERROR: Could not read value of -bd. Must be an integer > -1.")
		exit()
	if(build_system < 0):
		print("ERROR: Could not read value of -bd. Must be an integer > -1.")
		exit()

	try:
		topology_ranks = int(args.topology)
	except:
		print("ERROR: Could not read value of -topo. Must be an integer > -1.")
		exit()
	if(topology_ranks < 0):
		print("ERROR: Could not read value of -topo. Must be an integer > -1.")
		exit()

	if(args.curvature):
		if(args.membrane_thickness_optimisation):
			print("ERROR: Cannot optimise membrane thickness and run curvature minimisation.")
			exit()
		if(args.dual_membrane):
			print("Error: Cannot run curvature minimisation with -dm.")
			exit()

	if(args.predict_pg_layer):
		if(not args.dual_membrane):
			print("Error: Cannot predict PG cell wall if not using -dm")
			exit()

	if(build_system > 0):
		if(args.build_arguments == ""):
			print("ERROR: -bd_args must be supplied when using -bd.")
			exit()
		if(args.membrane_thickness_optimisation):
			print("WARNING: Cannot build with optimised membrane thickness.")

	list_ranges = args.transmembrane_residues.split(",")
	ranges = []
	if(list_ranges != [""]):
		for i in list_ranges:
			rang = i.strip()
			rang = rang.split("-")
			if(len(rang) != 2):
				print("ERROR: Could not read value of -tm. Must be a comma-separated list of ranges, e.g. 10-40,50-60.")
				exit()
			try:
				ranges.append([int(rang[0]),int(rang[1])])
			except:
				print("ERROR: Could not read value of -tm. All values must be an integer > 0.")
				exit()
			if(ranges[-1][0] <= 0 or ranges[-1][1] <= 0):
				print("ERROR: Could not read value of -tm. All values must be an integer > 0.")
				exit()
			if(ranges[-1][0] > ranges[-1][1]):
				print("ERROR: Could not read value of -tm. For a range x-y, x < y must be true.")
				exit()
		ranges = np.array(ranges)
		if(args.use_weights):
			print("ERROR: Cannot use -tm with -w.")
			exit()
	else:
		ranges = np.array([])

	fn = args.file_name

	if(not os.path.exists(fn)):
		print("ERROR: Cannot find file: "+fn)
		exit()

	orient_dir = args.output

	#Setting Martini itp file
	martini_file = str(args.itp_file.strip())

	if(not os.path.exists(martini_file)):
		print("ERROR: Cannot find file: "+martini_file)
		exit()

	#Creating folders to hold data
	if(orient_dir == None):
		if(not os.path.exists("Orient/")):
			os.mkdir("Orient/")
		orient_dir = "Orient/"
	else:
		if orient_dir[-1] != "/":
		    orient_dir+= "/"
		if(not os.path.exists(orient_dir)):
			os.mkdir(orient_dir)

	#-sl: everything is written to a working folder inside the output directory, and only the result is kept
	final_dir = None
	if(args.streamlined):
		final_dir = orient_dir
		orient_dir = final_dir+".mempro_work/"
		if(os.path.exists(orient_dir)):
			shutil.rmtree(orient_dir)
		os.mkdir(orient_dir)
		build_system = min(build_system,1)
		if(not any(a in ("-topo","--topology") for a in argv)):
			topology_ranks = 0
		topology_ranks = min(topology_ranks,1)

	#A .gro or .cif input is read and written as a PDB in the output directory, which is then used as the input
	try:
		fn = structure_io.as_pdb(fn,orient_dir,list(Reses)+[r.strip() for r in add_reses if r.strip()])
	except (ValueError,IndexError) as err:
		raise SystemExit("ERROR: Could not read "+fn+": "+str(err)) from err

	symmetry_axis = None
	symmetry_order = None
	symmetry_rmsd = None
	if args.symmetry:
		try:
			symmetry_axis,symmetry_order,symmetry_rmsd = detect_symmetry_axis(fn)
		except ValueError as err:
			raise SystemExit("ERROR: --symmetry: "+str(err)) from err
		print("Detected C%d symmetry axis (mean chain-fit RMSD %.2f A)"%(symmetry_order,symmetry_rmsd))

	timer = time.time()
	if(len(add_reses) > 0):
		if(len(add_reses[0]) > 0):
			for i in add_reses:
				#Once per process (-batch runs many proteins)
				if i in _added_residues:
					continue
				_added_residues.add(i)
				add_Reses(i,args.additional_residues_itp_file)
				if len(args.residue_cg_file) > 0:
					add_AtomToBeads(args.residue_cg_file.lstrip("/")+"/"+i+".pdb")

	#Creating a helper class that deals with loading the PDB files
	PDB_helper_test = PDB_helper(fn,args.use_weights,build_system,ranges,False,False)

	#Loading PDB
	file_offset = np.asarray(PDB_helper_test.load_pdb(),dtype=float)
	loaded = np.asarray(PDB_helper_test.all_poses,dtype=float)

	#Getting surface
	print("Getting surface residues...")
	jax.block_until_ready(PDB_helper_test.get_surface())
	print("Done")

	#We have to recenter when using -tm to allow for smoother rotations during the minimisation steps
	PDB_helper_test.recenter_bvals()

	#-c: the protein's symmetry axis, if it has one, for the shape of the membrane. It is turned along with the protein below
	shape_axis,shape_order = None,None
	if(args.curvature):
		try:
			shape_axis,shape_order,shape_rmsd,shared = detect_symmetry_axis(fn,whole=True)
			print("C%d symmetry of %.0f%% of the protein (mean chain-fit RMSD %.2f A)"%(shape_order,100*shared,shape_rmsd))
			if(shared < SHARED_SYMMETRY):
				print("This is the symmetry of a part of the protein only, so it is not used for the membrane's shape")
				shape_axis,shape_order = None,None
		except ValueError as err:
			print("No symmetry axis for the membrane's shape: "+str(err))
		before = np.asarray(PDB_helper_test.all_poses,dtype=float)

	#For periplasmic spanning proteins we start with the longest dimension in the Z-axis
	if(not args.dual_membrane and not args.symmetry):
		jax.block_until_ready(PDB_helper_test.starting_orientation_v2())

	if args.symmetry:
		angle = PDB_helper_test.align_symmetry_axis(symmetry_axis)
		print("Symmetry axis turned onto z; membrane tilt is constrained (input axis was %.1f degrees from z)"%angle)

	### FOR TESTING PURPOSES ONLY ##########################################
	if(not args.dual_membrane and not args.symmetry):
		PDB_helper_test.test_start([0,np.random.random()*np.pi,np.random.random()*np.pi/2])
	########################################################################

	#Here we create the potential field from a martini file.
	int_data = get_mem_def(martini_file)

	#We extract the data from the PDB helper class and pass it to the main orientation class
	#-dm: the long axis along z first (unless -la off), as the starting separation is estimated along z
	if(args.dual_membrane and args.long_axis == "on" and not args.symmetry):
		along = []
		if(args.segments == "on"):
			along = [n for (n,_,_),_ in two_membranes.starts(*backbone_in_frame(fn,file_offset,loaded,np.asarray(PDB_helper_test.all_poses,dtype=float)))]
		turned,by_segments = PDB_helper_test.align_long_axis(along)
		print("%s turned onto z for the double-membrane search (it was %.1f degrees from z)"%("Transmembrane segments" if by_segments else "Long axis",turned))
	data = PDB_helper_test.get_data()
	if(shape_axis is not None):
		after = np.asarray(PDB_helper_test.all_poses,dtype=float)
		u,_,vt = np.linalg.svd((before-before.mean(axis=0)).T@(after-after.mean(axis=0)))
		shape_axis = np.asarray(shape_axis)@u@np.diag([1.0,1.0,np.sign(np.linalg.det(u@vt))])@vt

	#Creating MemBrain class
	Mem_test = MemBrain(data,int_data,args.peripheral,0,args.predict_pg_layer,mem_data,args.curvature,args.dual_membrane,args.write_bfactors,ranker,args.symmetry)
	#-sl keeps no graphs, so they are not drawn
	Mem_test.make_plots = not args.streamlined

	#Setting up a spherical grid for local minima calculations
	angs = create_sph_grid(grid_size)
	#-dm: one more start with the membrane normal along the protein's long axis (unless -la off)
	if(args.dual_membrane and args.long_axis == "on"):
		la_angs,elongation,miss = long_axis_angs(Mem_test.surface_poses)
		angs = jnp.concatenate([jnp.asarray(la_angs,dtype=angs.dtype),angs])
		grid_size += 1
		print("Long-axis start added (long axis %.1f times the next; normal within %.1f degrees of it)"%(elongation,miss))
	#-dm: starts with the protein's own transmembrane segments in the two membranes (unless -seg off)
	placed,segments = (),()
	if(args.dual_membrane and args.segments == "on" and not args.symmetry):
		seg_angs,placed,what,segments,upright = segment_starts(fn,file_offset,loaded,np.asarray(PDB_helper_test.all_poses,dtype=float))
		if(len(what) > 0):
			angs = jnp.concatenate([jnp.asarray(seg_angs,dtype=angs.dtype),angs])
			grid_size += len(what)
			for w,(_,half),cos in zip(what,placed,upright):
				print("Start added from the transmembrane segments: membranes %.0f A apart, normal %s"%(2*half*cos,w))

	#Getting a starting insertion depth
	print("Getting initial insertion depth...")
	if(args.dual_membrane):
		zdist,zs = Mem_test.calc_start_for_ps_imp()
		start_z = jnp.array([[0,0,zs]])
	else:
		start_z = Mem_test.get_starts(angs)
		zdist = 0

	print("Done")
	print("Starting minimisation...")

	#Minimising on the grid
	Mem_test.minimise_on_grid(grid_size,start_z,zdist,angs,iters,placed)
	print("Done")
	print("Collecting minima information...")

	#Collating minima information
	cols,pot_grid = Mem_test.collect_minima_info(grid_size)
	if(sum(map(len,segments)) > 1 and ranker != "h"):
		Mem_test.put_both_membranes_first(*segments)
	print("Done")

	if(args.curvature and not args.peripheral):
		print("Fitting the shape of the membrane...")
		Mem_test.fit_shapes(args.curvature_shape,orient_dir,shape_axis,shape_order)
	else:
		print("Approximating minima depth...")
		Mem_test.approx_minima_depth_all(0.8,orient_dir)
	print("Done")

	if(not args.dual_membrane and args.rank == "auto" and Mem_test.rank_shapes is None):
		print("Re-ranking minima...")
		Mem_test.re_rank_minima(orient_dir)
		print("Done")

	if(args.membrane_thickness_optimisation):
		print("Optimising membrane thickness...")
		Mem_test.optimise_memt_all()
		print("Done")

	if(args.predict_pg_layer):
		print("Calculating PG cell wall position...")
		Mem_test.get_all_pg_pos(orient_dir,pgl_guess)
		print("Done")

	print("Writing data...")
	uni = uniprot_side.load_records(args.file_name,args.uniprot) if args.uniprot else None
	Mem_test.write_oriented(fn,orient_dir," ".join(argv),flipper,args.sidedness,uni,best_only=args.streamlined)
	if uni is not None and args.uniprot_report:
		uniprot_side.save(uni,final_dir or orient_dir)
	print("Done")

	if(build_system > 0):
		print("Building system...")
		Mem_test.build_oriented(orient_dir,args.build_arguments,args.insane_path)
		print("Done")

	if(topology_ranks > 0):
		print("Writing topology...")
		if(not PDB_helper_test.detect_atomistic()):
			print("Topology not written: it needs an atomistic input, for the secondary structure (DSSP).")
		else:
			try:
				from mempro import topology
			except ImportError:
				#Run as a script from a clone
				sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
				import topology
			for i in range(1,topology_ranks+1):
				rank_dir = orient_dir+"Rank_"+str(i)+"/"
				if(not os.path.exists(rank_dir+"oriented_rank_"+str(i)+".pdb")):
					break
				#Never the reason for a run to fail: the orientation is already written
				try:
					topology.write_topology(rank_dir+"oriented_rank_"+str(i)+".pdb",rank_dir+"Topology",rank_dir+"info_rank_"+str(i)+".txt",quiet=True)
				except Exception as err:
					print("WARNING: Could not write the topology of rank "+str(i)+": "+str(err))
		print("Done")

	if(final_dir is not None):
		write_streamlined(orient_dir,final_dir)
	else:
		print("Making graphs...")
		create_graphs(orient_dir,cols,pot_grid,angs,int(np.floor((np.sqrt(grid_size)*0.8))))
		print("Done")

	print("Total: "+str(np.round(time.time()-timer,3))+" s")

if __name__ == "__main__":
	main()
