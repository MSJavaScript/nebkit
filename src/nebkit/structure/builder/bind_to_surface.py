from ase.neighborlist import NeighborList, natural_cutoffs 
from ase import Atoms 
from ase.data import covalent_radii
from ase.optimize import MDMin
from ase.constraints import FixAtoms
from ase.io import read, write 

from typing import List, Tuple, Dict

from itertools import product
import os 

from scipy.spatial import Delaunay 
import numpy as np 
from rdkit import Chem 
from random import sample 

from nebkit.structure.calculator.atom_attractor import AtomAttractor
from nebkit.structure.calculator.match_reactants_and_products import RigidMDMin, AlignIniFinAtoms
from nebkit.structure.tools.structure import group_surface_layers
from nebkit.structure.utils import get_adsorbate_binding_atom_index, ase_atoms_to_mol, get_distance_periodic
from nebkit.structure.tools.matching import match_atom_indices
from nebkit.network.helper import _combine_atoms


def classify_surface_atoms(atoms:Atoms, 
                           indices:np.ndarray|list, 
                           sites:List[dict],
                           use_gcn:bool = False) -> List[List[int]]:
    '''
    Classify the surface atoms by (generalized) coordination number.
    Args:
        atoms: Atoms object of a surface.
        indices: The indices of the outmost surface atoms.
        sites: A list of dict, each dict has two fields, "idx" is the indices of atoms forming this site, "pos" is the position of this site.
        use_gcn: If gcn is used.
    '''    
    symbols = atoms.get_chemical_symbols()
    atom_types = list(set(symbols))
    n_types = len(atom_types)

    nl = NeighborList(natural_cutoffs(atoms), self_interaction=False, bothways=True)
    nl.update(atoms)
    natoms = len(atoms)
    neighbor_info = []
    
    for i in range(natoms):
        idx, offset = nl.get_neighbors(i)
        count_dict = {key:0 for key in atom_types}
        for j in idx:
            count_dict[symbols[j]] += 1
        # 每个原子的邻居是谁？这个原子周围不同种类的原子分别有几个
        neighbor_info.append({ "idx": idx,  "des": np.array([count_dict[key] for key in atom_types], dtype=int) })

    atoms_gcn = dict()
    for i in indices:
        # 计算广义配位数。它的定义是周围原子j相邻的各种原子数之和。这里省略了归一化因子
        if use_gcn:
            des = np.zeros((n_types, ), dtype=int)
            for j in neighbor_info[i]["idx"]:
                des += neighbor_info[j]["des"]
        else:
            des = neighbor_info[i]["des"]
        atoms_gcn[i] = des 

    # 构建每个位点的描述符号，每个位点都是由三个原子组成。
    # 为了保证置换不变性，把三个原子的描述符组装成 3*N的数组。
    # 其中N是原子种类的数目。数组每一行是一个原子的广义配位数
    collect_sites_des = []
    for site in sites:
        idx = site["idx"]
        site_des = np.vstack((atoms_gcn[idx[0]], atoms_gcn[idx[1]], atoms_gcn[idx[2]]))
        sort_idx = np.lexsort(tuple(site_des[:, i] for i in range(n_types)))
        site_des = site_des[sort_idx, :]
        site_des = site_des.flatten().tolist()
        collect_sites_des.append(tuple(site_des))
        
    sites_groups = dict()
    for i in range(len(collect_sites_des)):
        if collect_sites_des[i] in sites_groups:
            sites_groups[collect_sites_des[i]].append(i)
        else:
            sites_groups[collect_sites_des[i]] = [i]
    
    return [sites_groups[key] for key in sites_groups]


def get_outmost_atoms_for_surface(atoms:Atoms)->dict:
    '''
    使用三角形剖分找表面最表层的原子。这里假设表面真空层沿z方向，在z方向按照坐标对原子层分组。从上到下依次把原子层加进来，对(x,y)坐标点做三角形剖分。直到三角形的直径小于最小原子距离的1.5倍。使用这种方式可以找到带有缺陷的结合位点，例如FCC(111)去掉表层一些原子，此时下一层原子暴漏到表面。
    '''
    factor = 1.5 

    natoms = len(atoms)
    dist_mat = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dist_mat, np.inf)
    # 对每个原子，取最小距离
    nearest_dist = [np.min(dist_mat[i,:]) for i in range(natoms)]
    # 然后对最近的距离取中位数，这是考虑到可能表面有吸附原子。
    threshold = np.median(nearest_dist) * factor
    cell = atoms.get_cell()
    positions_ori = atoms.get_positions()
    collect_positions = [positions_ori.copy()]

    mapping = {i:[i] for i in range(natoms)}
    repeats = list(product([-1, 0, 1], repeat=2))
    repeats.remove((0, 0))
    for i, repeat in enumerate(repeats):
        positions_shifted = positions_ori.copy()
        positions_shifted += repeat[0]*cell[0] + repeat[1]*cell[1]
        collect_positions.append(positions_shifted)
        for j in range(natoms):
            mapping[j].append(j + natoms*(i+1))

    positions = np.vstack(collect_positions)
    tiled_atoms = Atoms(numbers = np.zeros((positions.shape[0], ), dtype=int)+1,
                        positions = positions,
                        cell = cell)
    indices = group_surface_layers(tiled_atoms)
    collect_indices = []
    ngroups = len(indices)
    for i in range(ngroups - 1, -1, -1):
        if i == ngroups - 1:
            collect_indices.extend(indices[i].tolist()) 
            tri = Delaunay(positions[collect_indices, :2])
        else:
            idx_of_simplex = tri.find_simplex(positions[indices[i], :2])
            # 寻找新的一组点所在的单形。如果这些新加入的点不在已有的单形中。
            # 或者它所在的单形不是足够小，则把该点加入 collect_indices
            collect_indices.extend([ int(indices[i][j]) for j in range(len(indices[i])) \
                                    if idx_of_simplex[j] == -1 or (not simplex_is_small_enough[idx_of_simplex[j]] ) ])
            tri = Delaunay(positions[collect_indices, :2])
        # 求每个小三角形三个点之间的距离
        simplices = tri.simplices
        indices_array = np.array(collect_indices, dtype=int)
        p0 = positions[indices_array[simplices[:, 0]], :2]
        p1 = positions[indices_array[simplices[:, 1]], :2]
        p2 = positions[indices_array[simplices[:, 2]], :2]
        d01 = np.sqrt(np.sum((p0 - p1)**2, axis=1))
        d02 = np.sqrt(np.sum((p0 - p2)**2, axis=1))
        d12 = np.sqrt(np.sum((p1 - p2)**2, axis=1))
        dist = np.vstack((d01, d02, d12))
        max_dist = np.max(dist, axis=0)
        simplex_is_small_enough = max_dist < threshold
        if np.all(simplex_is_small_enough):
            break 
    
    np.fill_diagonal(dist_mat, 0)
    indices = [i for i in collect_indices if i < natoms]
    sites = []

    collect_sites = set()
    for sim in simplices:
        a, b, c = indices_array[sim] 
        if (a in indices) or (b in indices) or (c in indices):
            in_cell_idx = []
            for i in range(natoms):
                if (a in mapping[i]) or (b in mapping[i]) or (c in mapping[i]):
                    in_cell_idx.append(i)
            in_cell_idx = tuple(sorted(in_cell_idx))
            if in_cell_idx in collect_sites:
                continue
            collect_sites.add(in_cell_idx)
            sites.append({
                "pos": (positions[a, :] + positions[b, :] + positions[c, :])/3,
                "idx": in_cell_idx
            })

    result = {
        "median_surf_atom_dist": threshold / factor,
        "dist_mat": dist_mat,
        "indices": indices,
        "sites": sites
    }
    return result

def get_gcn(atoms:Atoms, indices:np.ndarray|list):
    '''
    计算一个原子的广义配位数GCN，gcn用于原子位点的快速分类。
    '''
    nl = NeighborList(natural_cutoffs(atoms), self_interaction=False, bothways=True)
    nl.update(atoms)
    natoms = len(atoms)
    neighbor_list = []
    cn_max = 0
    for i in range(natoms):
        idx, offset = nl.get_neighbors(i)
        neighbor_list.append(idx)
        n_neighbor = len(idx)
        if n_neighbor > cn_max:
            cn_max = n_neighbor
    collect_result = []
    for i in indices:
        gcn = 0
        for j in neighbor_list[i]:
            gcn += len(neighbor_list[j])/float(cn_max)
        collect_result.append(gcn)
    return collect_result 



def visualize_sites(atoms, 
                    sites, 
                    sites_groups, 
                    surface_indices=None, 
                    save_name="surface_sites.png",
                    annotate_groups=True, 
                    annotate_sites=False):
    '''
    Visualize the surface sites found by `get_outmost_atoms_for_surface()` in a top view.

    Args:
        atoms: ASE `Atoms` object of the surface.
        sites: The `sites` list returned by `get_outmost_atoms_for_surface()`.
        sites_groups: The dict returned by `classify_surface_atoms()`.
            Keys are GCN descriptors, values are lists of site indices in `sites`.
        surface_indices: Atom indices to draw. Usually `result["indices"]`.
            If None, all atoms are drawn.
        save_name: Path of the output image.
        annotate_groups: If True, write the group index next to one representative site of each group.
        annotate_sites: If True, write the site index next to every site.
    '''
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ase.data import chemical_symbols
    from ase.data.colors import jmol_colors

    positions = atoms.get_positions()
    numbers = atoms.get_atomic_numbers()

    if surface_indices is None:
        surface_indices = list(range(len(atoms)))
    surface_indices = list(surface_indices)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    # Draw the exposed surface atoms.
    element_handles = {}
    for i in surface_indices:
        number = numbers[i]
        color = jmol_colors[number]
        symbol = chemical_symbols[number]
        ax.scatter(positions[i, 0], positions[i, 1], s=230, color=color,
                   edgecolor="black", linewidth=0.6, zorder=2)
        element_handles[symbol] = Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=color,
            markeredgecolor="black", markersize=9, label=symbol
        )

    # Draw the unit cell.
    cell = atoms.get_cell()
    cell_corners = np.array([
        [0.0, 0.0],
        [cell[0, 0], cell[0, 1]],
        [cell[0, 0] + cell[1, 0], cell[0, 1] + cell[1, 1]],
        [cell[1, 0], cell[1, 1]],
        [0.0, 0.0],
    ])
    ax.plot(cell_corners[:, 0], cell_corners[:, 1], color="0.45",
            linewidth=1.0, linestyle="--", zorder=1)

    # Draw sites, one color per GCN group.
    cmap = plt.get_cmap("tab20")
    site_handles = []
    for group_index, site_indices in enumerate(sites_groups):
        color = cmap(group_index % 20)
        site_positions = np.array([sites[i]["pos"] for i in site_indices])
        ax.scatter(site_positions[:, 0], site_positions[:, 1], marker="^", s=95,
                   color=color, edgecolor="black", linewidth=0.6, zorder=3)
        site_handles.append(Line2D(
            [0], [0], marker="^", color="none", markerfacecolor=color,
            markeredgecolor="black", markersize=9,
            label=f"group {group_index} (n={len(site_indices)})"
        ))

        if annotate_groups:
            # Several groups can share the same centroid because the site sets are
            # symmetric. Label one representative site per group instead.
            representative = sites[site_indices[0]]["pos"]
            ax.text(representative[0] + 0.18, representative[1] + 0.18,
                    f"G{group_index}", ha="left", va="bottom",
                    fontsize=7, fontweight="bold", zorder=4, color="black",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor=color, alpha=0.8))

        if annotate_sites:
            for site_index in site_indices:
                pos = sites[site_index]["pos"]
                ax.text(pos[0], pos[1], str(site_index), ha="left", va="bottom",
                        fontsize=6, color="0.25", zorder=5)

    ax.set_aspect("equal")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_title(f"Surface sites: {len(sites)} sites in {len(sites_groups)} GCN groups")

    handles = list(element_handles.values()) + site_handles
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=8, frameon=True, title="Elements / site groups")

    fig.tight_layout()
    fig.savefig(save_name, dpi=300, bbox_inches="tight")
    print(f"Saved site visualization to {save_name}")
    return fig, ax


def get_surface_sites_info(surface:Atoms):
    
    result = get_outmost_atoms_for_surface(surface)
    groups = classify_surface_atoms(surface, result["indices"], result["sites"])
    info = {
        "outmost_atoms_indices": result["indices"],
        "median_dist": result["median_surf_atom_dist"],
        "sites": result["sites"],
        "groups": groups
    }
    # if visual_path:
    #     save_name = os.path.join(visual_path, "surface_sites.png")
    #     visualize_sites(surface, result["sites"], groups, result["indices"], save_name)                      
    return info 

def _bind_single_ads_to_surface(ads:Atoms,
                                ads_radius:float,
                                ads_center: np.ndarray,
                                ads_binding_index:List[int],
                                surface:Atoms,
                                surface_sites: dict,
                                sites_group_indices:List[int]):
    nsurf_atom = len(surface)
    surface_cell = surface.get_cell()
    result = []
    for sgi in sites_group_indices:
        site_pos = surface_sites["sites"][surface_sites["groups"][sgi][0]]["pos"]
        new_center = np.array([site_pos[0], site_pos[1], site_pos[2] + ads_radius + 2.0])
        new_ads = ads.copy()

        #减去旧的中心换成新的中心
        new_ads.set_positions(ads.positions - ads_center + new_center) 
        combined = surface + new_ads 

        # 把吸附物吸引到指定的位点
        # (ads_binding_index, [b_i])
        combined.calc = AtomAttractor(nsurf_atoms = nsurf_atom, 
                                      cell = surface_cell ,
                                      attraction_pairs=[
                                        {
                                            "ads_atom_indices": ads_binding_index,
                                            "attract_points": [ site_pos.tolist() ],
                                            "radius": [surface_sites["median_dist"]*0.5 ]
                                        }
                                    ])
        opt = MDMin(combined, logfile='tmp.log', trajectory='tmp.traj')
        opt.run(fmax=0.2, steps=50)
        result.append(combined)
    return result


# 如果表面和吸附物数量较少，可以直接调用该函数
def bind_single_ads_to_surface(ads:Atoms,
                               surface:Atoms,
                               surface_sites: dict,
                               sites_group_indices:List[int]) -> List[Atoms]:
    '''
    Bind an adsorbate to the surface, sampling all possible binding sites.
    Args:
        ads: Adsorbate `ase.Atoms` object.
        surface: Surface `ase.Atoms` object.
        surface_sites: A dict containing the information of surface sites. It should have the following keys:
            - "outmost_atoms_indices": A list containing the atomic indices of outmost atoms of the surface.
            - "median_dist": The median of the distances among surface atoms.
            - "sites": A list of dict. Each dict has two fields:
                + "idx": a tuple, 3 atomic indices of surface atoms.
                + "pos": The position of the site, mean Cartesian coordinates of the three atoms.
            - "groups": A list, each item is a list of int, representing a group of surface sites.
        sites_group_indices: The indices of select sites groups.
    ''' 

    # 获取吸附物的吸附原子
    index = get_adsorbate_binding_atom_index(ads)
    ads_radius = np.max(ads.get_all_distances(mic=True))*0.5 \
        + np.max([ covalent_radii[a] for a in ads.get_atomic_numbers() ])
    ads_center = np.mean(ads.positions, axis=0)
    # 如果是物理吸附，直接取表面的中心
    if index is None:
        surf_center = np.mean(surface.positions, axis=0)
        new_center = np.array([surf_center[0], 
                               surf_center[1],  
                               np.max(surface.positions[:, 2]) + ads_radius + 1.0])
        new_ads = ads.copy()
        new_ads.set_positions(ads.positions - ads_center + new_center)
        return [ surface + new_ads ]

    result = _bind_single_ads_to_surface(ads = ads,
                                         ads_radius = ads_radius,
                                         ads_center = ads_center,
                                         ads_binding_index = index,
                                         surface = surface,
                                         surface_sites = surface_sites,
                                         sites_group_indices = sites_group_indices)
    return result
    


def _bind_ini_fin_to_surface(total_atoms:Atoms,
                             total_atoms_radius: float,
                             total_atoms_center: np.ndarray,
                             total_binding_index: List[List[int]],
                             mapping_index: List[int],
                             surface: Atoms,
                             surface_sites: dict,
                             sites_group_indices:List[int],
                             is_symmetric:bool = False,
                             exchange_sites:bool = False):
    '''
    Args:
        total_atoms: 反应物 + 产物的ase.Atoms对象。
        total_atoms_radius: 反应物+产物中原子间距离最大值*0.5+最大原子半径。
        total_atoms_center: 反应物 + 产物的Atoms对象的中心。
        total_binding_index: 反应物+产物中结合原子的索引。
        mapping_index: 反应物到产物原子序号的对应。
        surface: 表面的ase.Atoms对象。
        surface_sites: 一个包含表面位点信息的字典。
        sites_group_indices: 表面位点组的索引。
        is_symmetric: 是否是对称反应。例如O+O<->O2
        exchange_sites: 是否对不对称反应交换位点。
    '''
    nsurf_atoms = len(surface)
    cell = surface.get_cell()
    inv_cell = np.linalg.inv(cell)
    natoms = int(len(total_atoms)/2)
    median_dist = surface_sites["median_dist"]

    if len(surface.constraints) != 0:
        fix_indices = surface.constraints[0].get_indices()
        constraints = FixAtoms(indices=fix_indices)
    else:
        constraints = None 

    ini_result = []
    fin_result = []
    ads_index = []

    # 如果初末态都只有一个片段，则只需要遍历依次位点
    if len(total_binding_index) == 1:
        ii = 0
        for sgi in sites_group_indices:
            ads_index.append(ii)
            ii += 1
            site_pos = surface_sites["sites"][surface_sites["groups"][sgi][0]]["pos"]
 
            # 把total_atoms 放在位点上方
            new_total_atoms:Atoms = total_atoms.copy()
            new_center = np.array([site_pos[0], site_pos[1], site_pos[2] + total_atoms_radius])
            new_total_atoms.set_positions(total_atoms.positions - total_atoms_center + new_center)
            surf_and_total_atoms:Atoms = surface + new_total_atoms

            surf_and_total_atoms.calc = AtomAttractor(
                nsurf_atoms=nsurf_atoms,
                cell = cell,
                attraction_pairs=[
                    {
                        "ads_atom_indices": total_binding_index[0],
                        "attract_points": [site_pos.tolist()],
                        "radius": [ median_dist * 0.5]
                    }
                ] 
            )
            opt = MDMin(surf_and_total_atoms, logfile='tmp.log', trajectory='tmp.traj')
            opt.run(fmax=0.2, steps=50)
        
            ini_state_index = np.arange(nsurf_atoms + natoms)
            fin_state_index = np.concatenate((np.arange(nsurf_atoms), np.array(mapping_index) + nsurf_atoms + natoms))
            ini_result.append(Atoms(cell = surf_and_total_atoms.get_cell(),
                                    numbers = surf_and_total_atoms.numbers[ini_state_index],
                                    positions = surf_and_total_atoms.positions[ini_state_index],
                                    pbc = [True, True, True]))
            fin_result.append(Atoms(cell = surf_and_total_atoms.get_cell(),
                                    numbers = surf_and_total_atoms.numbers[fin_state_index],
                                    positions = surf_and_total_atoms.positions[fin_state_index],
                                    pbc = [True, True, True]))
    else: # 有两个片段
        # 获取所有的合理位点组合以及新的中心
        ii = 0
        n_selected_groups = len(sites_group_indices)
        for i in range(n_selected_groups):
            i_sites_cart = np.array([
                surface_sites["sites"][k]["pos"] for k in surface_sites["groups"][sites_group_indices[i]]
            ])
            for j in range(n_selected_groups):
                j_sites_cart = np.array([
                    surface_sites["sites"][k]["pos"] for k in surface_sites["groups"][sites_group_indices[j]]
                ])
                dist_matrix = get_distance_periodic(i_sites_cart, j_sites_cart, cell)

                candidates = []
                for a in range(i_sites_cart.shape[0]):
                    for b in range(j_sites_cart.shape[0]):
                        if median_dist - 0.2 < dist_matrix[a,b] < median_dist * 2:
                            candidates.append((a, b, dist_matrix[a,b])) 
                if len(candidates) == 0:
                    continue
                candidates.sort(key = lambda x: x[2])
                a, b, _ = candidates[0]
                a = i_sites_cart[a]
                b = j_sites_cart[b]

                vec = a - b 
                vec = vec.reshape((1,3)) @ inv_cell
                vec -= np.round(vec)
                vec = vec @ cell 

                new_center = 0.5 * vec + a
                new_center = new_center.reshape((3, ))
                new_center[2] += total_atoms_radius + 3.0

                new_total_atoms:Atoms = total_atoms.copy()
                
                # 先减去自身的中心方便执行旋转操作
                new_total_atoms.set_positions(total_atoms.positions - total_atoms_center)
                new_total_atoms.rotate(np.random.random()*90-45, np.random.random((3, ))-0.5)
                new_total_atoms.positions += new_center # 然后设置新的中心
                
                surf_and_total_atoms:Atoms = surface + new_total_atoms
                surf_and_total_atoms_2 = surf_and_total_atoms.copy()

                # 初态和末态的索引
                ini_state_index = np.arange(nsurf_atoms + natoms)
                fin_state_index = np.concatenate((np.arange(nsurf_atoms), np.array(mapping_index) + nsurf_atoms + natoms))

                surf_and_total_atoms.calc = AtomAttractor(
                    nsurf_atoms = nsurf_atoms,
                    cell = cell,
                    attraction_pairs=[
                        {
                            "ads_atom_indices": total_binding_index[0],
                            "attract_points": [a.tolist()],
                            "radius": [ median_dist * 0.5]
                        },
                        {
                            "ads_atom_indices": total_binding_index[1],
                            "attract_points": [b.tolist()],
                            "radius": [ median_dist * 0.5]
                        }
                    ]

                )
                
                opt = RigidMDMin(surf_and_total_atoms, 
                                 [np.arange(nsurf_atoms, len(surf_and_total_atoms))],
                                 logfile='tmp.log', trajectory='tmp.traj')
                # opt = MDMin(surf_and_total_atoms, logfile='tmp.log', trajectory='tmp.traj')
                opt.run(fmax=0.2, steps=100)
                ini_result.append(Atoms(cell = surf_and_total_atoms.get_cell(),
                                    numbers = surf_and_total_atoms.numbers[ini_state_index],
                                    positions = surf_and_total_atoms.positions[ini_state_index],
                                    pbc = [True, True, True]))
                
                fin_result.append(Atoms(cell = surf_and_total_atoms.get_cell(),
                                    numbers = surf_and_total_atoms.numbers[fin_state_index],
                                    positions = surf_and_total_atoms.positions[fin_state_index],
                                    pbc = [True, True, True]))
                
                if i == j:
                    ads_index.append(ii)
                ii += 1
                # 只有当两个结合位点不同时，考虑两个物种的互换
                if i != j and (not is_symmetric) and exchange_sites: 
                    ii += 1
                    #[(total_binding_index[0], [b]), (total_binding_index[1], [a])]
                    surf_and_total_atoms_2.calc = AtomAttractor(
                        nsurf_atoms=nsurf_atoms, 
                        cell=cell,
                        attraction_pairs=[
                            {
                                "ads_atom_indices": total_binding_index[0],
                                "attract_points": [b.tolist()],
                                "radius": [ median_dist * 0.5]
                            },
                            {
                                "ads_atom_indices": total_binding_index[1],
                                "attract_points": [a.tolist()],
                                "radius": [ median_dist * 0.5]
                            }
                        ]
                    )
                    opt = RigidMDMin(surf_and_total_atoms_2,
                                     [np.arange(nsurf_atoms, len(surf_and_total_atoms_2))],
                                     logfile='tmp2.log', trajectory='tmp2.traj')
                    
                    #opt = MDMin(surf_and_total_atoms_2, logfile='tmp2.log', trajectory='tmp2.traj')
                    opt.run(fmax=0.2, steps=100)
                    ini_result.append(Atoms(cell = surf_and_total_atoms_2.get_cell(),
                                        numbers = surf_and_total_atoms_2.numbers[ini_state_index],
                                        positions = surf_and_total_atoms_2.positions[ini_state_index],
                                        pbc = [True, True, True]))
                    
                    fin_result.append(Atoms(cell = surf_and_total_atoms_2.get_cell(),
                                        numbers = surf_and_total_atoms_2.numbers[fin_state_index],
                                        positions = surf_and_total_atoms_2.positions[fin_state_index],
                                        pbc = [True, True, True]))
    if constraints:
        for item in ini_result:
            item.set_constraint(constraints)
        for item in fin_result:
            item.set_constraint(constraints)
    return ini_result, fin_result, ads_index

# 如果NEB的数据较少，可以调用该函数
def bind_ini_fin_to_surface(ini:List[Atoms],
                            fin:List[Atoms],
                            surface:Atoms,
                            surface_sites:dict,
                            sites_group_indices:List[int],
                            exchange_sites:bool = False) -> Tuple[List[Atoms], List[Atoms]]:
    '''
    Build ini and fin states for NEB calculation.
    Args:
        ini: The list of `Atoms` objects of initial state molecular fragments.
        fin: The list of `Atoms` objects of final state molecular fragments.
        surface: Atoms object of clean surface.
        surface_sites: A dict containing the information of surface sites. It should have the following keys:
            - "outmost_atoms_indices": A list containing the atomic indices of outmost atoms of the surface.
            - "median_dist": The median of the distances among surface atoms.
            - "sites": A list of dict. Each dict has two fields:
                + "idx": a tuple, 3 atomic indices of surface atoms.
                + "pos": The position of the site, mean Cartesian coordinates of the three atoms.
            - "groups": A list, each item is a list of int, representing a group of surface sites.
        sites_group_indices: The indices of select sites groups.
        exchange_sites: If the sites are exchanged for asymmetric reactions.
    '''
    ini_smiles_list = [Chem.MolToSmiles(ase_atoms_to_mol(item)) for item in ini]
    ini_combined = _combine_atoms(ini)

    fin_smiles_list = [Chem.MolToSmiles(ase_atoms_to_mol(item)) for item in fin]
    fin_combined = _combine_atoms(fin)

    # 匹配初末态的原子序号
    mapping_index, _, _ = match_atom_indices(ini_combined, fin_combined)
    start = 0
    reactants_index = []
    products_index = []
    for atoms in ini:
        reactants_index.append(start + np.arange(len(atoms)))
        start += len(atoms)
    for atoms in fin:
        products_index.append(start + np.arange(len(atoms)))
        start += len(atoms)

    total_atoms = ini_combined + fin_combined
    total_atoms.calc = AlignIniFinAtoms(reactants_index, products_index, mapping_index, total_atoms)
    opt = RigidMDMin(total_atoms, 
                        index_group=reactants_index + products_index,
                        logfile="RigidMDMin.log", 
                        trajectory="RigidMDMin.traj")
    opt.run(fmax=0.2, steps=50)

    total_atoms_radius = np.max(total_atoms.get_all_distances(mic=True))*0.5 \
        + np.max([ covalent_radii[a] for a in ini_combined.get_atomic_numbers() ])
    total_atoms_center = np.mean(total_atoms.positions, axis=0)

    
    reactants_binding_index = []
    products_binding_index = []

    start = 0
    for frag in ini:
        bidx = get_adsorbate_binding_atom_index(frag)
        if not bidx is None:
            reactants_binding_index.append([int(bid+start) for bid in bidx])
        else:
            reactants_binding_index.append(None)
        start += len(frag)
    
    for frag in fin:
        bidx = get_adsorbate_binding_atom_index(frag)
        if not bidx is None:
            products_binding_index.append([int(bid+start) for bid in bidx])
        else:
            products_binding_index.append(None)
        start += len(frag)
         
    # 找结合的原子
    nfrag_ini = len(ini)
    nfrag_fin = len(fin)

    # 如果有两个片段，则这两个片段必定有分别有可结合的原子，其中任何一个片段都不可能是饱和的
    is_symmetric = False 

    if nfrag_fin == 2: 
        if fin_smiles_list[0] == fin_smiles_list[1]:
            is_symmetric = True 
        total_binding_index = products_binding_index
    elif nfrag_ini == 2:
        if ini_smiles_list[0] == ini_smiles_list[1]:
            is_symmetric = True 
        total_binding_index = reactants_binding_index
    else: # 初末态都只有一个片段
        total_binding_index = []
        for item in reactants_binding_index+products_binding_index:
            if item:
                total_binding_index.extend(item)
        total_binding_index = [total_binding_index]
    
    ini_result, fin_result, _ = _bind_ini_fin_to_surface(total_atoms=total_atoms,
                                                      total_atoms_radius=total_atoms_radius,
                                                      total_atoms_center=total_atoms_center,
                                                      total_binding_index=total_binding_index,
                                                      mapping_index=mapping_index,
                                                      surface=surface,
                                                      surface_sites = surface_sites,
                                                      sites_group_indices = sites_group_indices,
                                                      is_symmetric=is_symmetric,
                                                      exchange_sites=exchange_sites)

    return (ini_result, fin_result)
