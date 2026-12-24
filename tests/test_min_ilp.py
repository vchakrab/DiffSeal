"""Unit tests for Min solved with Gurobi (mechanisms.min_mask_ilp).

Semantics under test (paper Sec. 2.3 / Def. of Min): cells 0..z-1 form the deletion zone, cell z is the target c*.
An edge (premise bitmask, head, weight) infers its head once every premise cell is known; c* starts unknown.
Min = the smallest mask M of zone cells such that c* is not in the closure of (zone \\ M). Ties: the mask
min_mask_enum returns (first in itertools.combinations order).

The oracle below is written independently of dseal.hypergraph (its own closure, its own brute force over all 2^z
masks), so the tests do not inherit a bug from the code they check.
Run:  python -m pytest tests -q
"""
import os, sys, random
from itertools import combinations
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
gp = pytest.importorskip('gurobipy')
from dseal.hypergraph import Hyper
from dseal import mechanisms as mech


# ---------------------------------------------------------------- independent oracle
def closure(edges, known):
    known = set(known)
    while True:
        new = {h for pm, h, _ in edges if h not in known and all(c in known for c in cells(pm))}
        if not new:
            return known
        known |= new


def cells(pm):
    return [i for i in range(pm.bit_length()) if (pm >> i) & 1]


def blocked(edges, z, M):
    return z not in closure(edges, [c for c in range(z) if not (M >> c) & 1])


def oracle(edges, z):
    """Smallest blocking mask, first in combinations order; the full zone if nothing blocks."""
    for s in range(z + 1):
        for comb in combinations(range(z), s):
            M = sum(1 << c for c in comb)
            if blocked(edges, z, M):
                return M
    return (1 << z) - 1


def ilp(edges, z):
    return mech.min_mask_ilp(Hyper(z + 1, edges, z), z)


def m(*c):
    return sum(1 << i for i in c)


def E(prem, head, w=1.0):
    return (m(*prem), head, w)


# ---------------------------------------------------------------- hand-made edge cases (z = target index)
CASES = [
    # name,                                    z, edges,                                              expected mask
    ('no edges: nothing to delete',             3, [],                                                     m()),
    ('no zone cells, no edges',                 0, [],                                                     m()),
    ('no zone cells, unconditional edge',       0, [E([], 0)],                                             m()),
    ('single direct edge',                      1, [E([0], 1)],                                            m(0)),
    ('edge with unused zone cells',             4, [E([2], 4)],                                            m(2)),
    ('multi-cell premise: break one cell',      3, [E([0, 1, 2], 3)],                                      m(0)),
    ('two parallel derivations',                2, [E([0], 2), E([1], 2)],                                 m(0, 1)),
    ('cascade: deleted cell re-derived',        2, [E([0], 1), E([1], 2)],                                 m(0, 1)),
    ('cascade with two sources',                3, [E([0], 1), E([2], 1), E([1], 3)],                      m(0, 1, 2)),
    ('cheaper to cut the premise than the head',3, [E([0], 1), E([1, 2], 3)],                              m(2)),
    ('cycle between zone cells',                2, [E([0], 1), E([1], 0), E([0], 2)],                      m(0, 1)),
    ('c* in a premise cannot help (unknown)',   1, [E([1], 0), E([0], 1)],                                 m(0)),   # {c*}->0, {0}->c*
    ('c* and a zone cell in a premise',         2, [E([1, 2], 0), E([0], 2)],                              m(0)),   # {1,c*}->0
    ('self-loop on c* only',                    2, [E([2], 2)],                                            m()),
    ('edge whose premise holds its head',       1, [E([0], 0), E([0], 1)],                                 m(0)),
    ('duplicate edges, different weights',      2, [E([0, 1], 2, .05), E([0, 1], 2, 1.0), E([0, 1], 2, .3)], m(0)),
    ('weight is ignored (weak edge counts)',    1, [E([0], 1, 1e-6)],                                      m(0)),
    ('unconditional edge into c*: unblockable', 3, [E([], 3), E([0], 3)],                                  m(0, 1, 2)),
    ('always-derivable cell feeds c*: unblockable', 2, [E([], 0), E([0], 2), E([1], 2)],                   m(0, 1)),
    ('tie-break: first in combinations order',  3, [E([1, 2], 3), E([0, 2], 3)],                           m(2)),
    ('tie-break among size-2 masks',            4, [E([0, 1], 4), E([2, 3], 4)],                           m(0, 2)),
]


@pytest.mark.parametrize('name,z,edges,expected', CASES, ids=[c[0] for c in CASES])
def test_edge_cases(name, z, edges, expected):
    want = oracle(edges, z)
    if expected is not None:
        assert want == expected, f'oracle disagrees with the hand-computed answer ({bin(want)} vs {bin(expected)})'
    got = ilp(edges, z)
    assert got == want, f'ILP {bin(got)} vs oracle {bin(want)}'
    assert got == mech.min_mask_enum(Hyper(z + 1, edges, z), z)


def test_returned_mask_always_blocks_and_is_minimal_size():
    edges = [E([0], 1), E([1, 2], 3), E([3], 5), E([4], 5), E([2], 4)]
    M = ilp(edges, 5)
    assert blocked(edges, 5, M)
    k = bin(M).count('1')
    assert not any(blocked(edges, 5, m(*c)) for c in combinations(range(5), k - 1))


# ---------------------------------------------------------------- larger graphs (beyond what enum handles quickly)
def test_large_single_edge():
    z = 40   # 81 variables, inside the size-limited licence
    assert ilp([E(range(z), z)], z) == m(0)


def test_large_star_needs_every_cell():
    z = 40
    assert ilp([E([i], z) for i in range(z)], z) == (1 << z) - 1


def test_large_chain():
    # 0 -> 1 -> ... -> z-1 -> c*, plus a side edge {z-1, side cells} -> c*: the whole chain must go
    z = 30
    edges = [E([i], i + 1) for i in range(z - 1)] + [E([z - 1], z)]
    assert ilp(edges, z) == (1 << z) - 1
    edges = [E([i], i + 1) for i in range(z - 2)] + [E([z - 2, z - 1], z)]
    assert ilp(edges, z) == m(z - 1)      # cut the side cell instead of the chain


# ---------------------------------------------------------------- randomized property tests
def random_graph(rng, z):
    edges = []
    for _ in range(rng.randint(0, 4 * z)):
        h = z if rng.random() < .5 else rng.randrange(z + 1)
        p = rng.choice([.1, .25, .45])
        prem = [c for c in range(z + 1) if c != h and rng.random() < (p if c < z else .15)]
        if not prem and rng.random() < .9 and z > 0:
            prem = [rng.randrange(z)]
        edges.append(E(prem, h, rng.random()))
    return edges


@pytest.mark.parametrize('seed', range(4))
def test_random_against_oracle(seed):
    rng = random.Random(seed)
    for _ in range(400):
        z = rng.randint(0, 10)
        edges = random_graph(rng, z)
        want, got = oracle(edges, z), ilp(edges, z)
        assert got == want, (z, edges, bin(got), bin(want))


def p2e2_size(edges, z):
    """P2E2's ilpApproach (HPI-Information-Systems/P2E2-Erasure, Main.ilpApproach) on directed edges:
    a_c* = 1; BFS over the edges inferring each reached cell; per edge into j: sum_{x in premise} a_x >= a_j."""
    env = mech._grb_env()[1]; GRB = gp.GRB
    md = gp.Model(env=env); a = {z: md.addVar(lb=1, ub=1, vtype=GRB.BINARY)}; todo, seen = [z], {z}
    while todo:
        j = todo.pop(0)
        for pm, h, _ in edges:
            if h != j:
                continue
            for x in cells(pm):
                if x not in a:
                    a[x] = md.addVar(vtype=GRB.BINARY)
                if x not in seen:
                    seen.add(x); todo.append(x)
            md.addConstr(gp.quicksum(a[x] for x in cells(pm)) >= a[j])
    md.setObjective(gp.quicksum(a.values()), GRB.MINIMIZE); md.optimize()
    if md.Status != GRB.OPTIMAL:
        return None
    return round(md.ObjVal) - 1


def test_random_same_size_as_p2e2_ilp():
    rng = random.Random(7)
    for _ in range(500):
        z = rng.randint(1, 10)
        edges = random_graph(rng, z)
        ref = p2e2_size(edges, z)
        if ref is None:          # P2E2 infeasible <=> no mask blocks c*
            assert not blocked(edges, z, (1 << z) - 1)
            continue
        assert bin(ilp(edges, z)).count('1') == ref


def test_dispatcher_follows_config(monkeypatch):
    edges, z = [E([0, 1], 2), E([1], 0)], 2
    H = Hyper(z + 1, edges, z)
    monkeypatch.setattr(mech, 'MIN_SOLVER', 'ilp'); a = mech.min_mask(H, z)
    monkeypatch.setattr(mech, 'MIN_SOLVER', 'enum'); b = mech.min_mask(H, z)
    assert a == b == oracle(edges, z)
