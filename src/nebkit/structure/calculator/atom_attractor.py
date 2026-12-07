from typing import List,Tuple 
import numpy as np 

from ase.data import covalent_radii
from ase import Atoms 
from ase.calculators.calculator import Calculator, all_changes

from itertools import product

from .tools import rigid_body_forces

class AtomAttractor(Calculator):
    '''
    这个类用于把初态和末态摆放到表面上。ReactionHelper会主动把原子编号排序同时进行原子对齐（例如对于CO2解离反应，如何CO2相对于解离后的CO+O旋转了180°，ReactionHelper会纠正过来）。不能把反应物和产物分开，或把分子片段拆开分别往表面上放，因为这会破坏已有的原子序号或对齐的原子位置。所以这里选择的做法是，把反应物和产物维持在组合的状态，分别找它们的键合原子和吸附位点，把整个反应物和产物都吸引过去。
    '''
    def __init__(self, 
                nsurf_atoms:int,
                cell:np.ndarray,
                attraction_pairs: List[dict],
                **kwargs):
        Calculator.__init__(self, **kwargs)
        # 总是假设表面原子在前，吸附物原子在后
        self.nsurf_atoms = nsurf_atoms

        # atom_group_pairs 是一个dict的列表
        # 每个dict包含3个字段
        # - ads_atom_indices: 吸附物在原本的吸附分子中的原子索引列表
        # - attract_points: 吸引点坐标的列表。例如[[x1,y1,z1], [x2,y2,z2]]
        # - radius: 吸引点的有效共价半径
        attract_points = []
        attract_points_radius = []
        all_pairs = []
        for item in attraction_pairs:
            nat_before = len(attract_points)
            nat_add = len(item["attract_points"])
            atp_indices = list(range(nat_before, nat_before+nat_add))
            attract_points.extend(item["attract_points"])
            attract_points_radius.extend(item["radius"])
            all_pairs.extend(product(item["ads_atom_indices"], atp_indices))

        self.attract_points = np.array(attract_points)
        self.attract_points_radius = np.array(attract_points_radius)
        self.attract_points_direct = np.linalg.matmul(self.attract_points, np.linalg.inv(cell))
        self.all_pairs = all_pairs
        self.implemented_properties = ["energy", "forces"]
    
    def calculate(self,
                  atoms:Atoms=None,
                  properties=["energy", "forces"],
                  system_changes=all_changes):

        super().calculate(atoms)
        natoms = len(atoms)
        cell = atoms.get_cell()
        inv_cell = np.linalg.inv(cell)
        number = atoms.get_atomic_numbers()
        radius = covalent_radii[number]

        pos_ads = atoms.positions[self.nsurf_atoms:, :]     #吸附物原子的位置
        pos_remain = atoms.positions[0:self.nsurf_atoms, :] #表面原子的位置

        direct_ads = pos_ads @ inv_cell
        direct_remain = pos_remain @ inv_cell  
        diff_direct = direct_ads[:, np.newaxis, :] - direct_remain[np.newaxis, :, :]
        diff_direct = diff_direct - np.round(diff_direct)
        diff_cart = diff_direct @ cell 
        dist_cart = np.sqrt(np.sum(diff_cart**2, axis=2)) #(N_rigid, N_attra) 每个吸附物原子离表面原子的距离

        radius_ads = radius[self.nsurf_atoms:]
        radius_surf = radius[0:self.nsurf_atoms]
        radius_sum = radius_ads[:, np.newaxis] + radius_surf[np.newaxis, :]
        aa = 2 ** (1.0/6)

        flag = dist_cart > radius_sum * aa 

        d = dist_cart + 0.01 #(Nads, Nsurf)
        a = radius_sum / d   #(Nads, Nsurf)
        a6 = a**6            #(Nads, Nsurf)
        e_array = 4*a6*(a6-1) #(Nads, Nsurf)
        f_array = 24*a6*(2*a6-1)/d
        f_array = f_array[:,:,np.newaxis]*diff_cart #(Nads, Nsurf, 3)

        # 上面是LJ的排斥势，阻止吸附物原子跟表面原子重叠
        # 把吸引区域的设为0，因为它们太小改成二次函数势
        e_array[flag] = 0 
        f_array[flag] = 0 
        E = np.sum(e_array)
        forces = np.zeros((natoms, 3))
        forces[self.nsurf_atoms:, :] = np.sum(f_array, axis=1)

        # 下面计算吸引点跟吸附物原子之间的吸引势（二次函数）
        # 吸引点都是吸附位点，例如fcc(111)面上三个最近邻原子的坐标相加除以3，得到hollow位的一个坐标。
        # 计算吸引点跟吸附物原子之间的距离 
        diff_direct2 = direct_ads[:, np.newaxis, :] - self.attract_points_direct[np.newaxis, :, :]
        diff_direct2 = diff_direct2 - np.round(diff_direct2)
        diff_cart2 = diff_direct2 @ cell 
        dist_cart2 = np.sqrt(np.sum(diff_cart2**2, axis=2)) 
        # 假设吸引点的共价半径都是max_radius
        factor = 5.0
        # 再遍历每个pair，如果大于最小值点的距离加二次函数吸引势
        for i, j in self.all_pairs:
            rs = radius_ads[i] + self.attract_points_radius[j]
            if dist_cart2[i, j] > rs * aa:
                dr = dist_cart2[i, j] - rs * aa
                E += factor*dr**2
                forces[i+self.nsurf_atoms, :] += -2*factor*dr*diff_cart2[i, j]/dist_cart2[i, j]
        forces[self.nsurf_atoms:, :] = rigid_body_forces(pos_ads, forces[self.nsurf_atoms:, :])
        self.results = {}
        self.results["energy"] = E
        self.results["forces"] = forces

 