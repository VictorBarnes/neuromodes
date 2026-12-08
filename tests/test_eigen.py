from pathlib import Path

import numpy as np
import pytest
from lapy import TetMesh, TriaMesh
from lapy.shapedna import normalize_ev

from neuromodes.eigen import EigenSolver, align_basis, get_eigengroup_inds, is_orthonormal_basis
from neuromodes.io import fetch_example_map, fetch_example_surf, fetch_example_vol
from neuromodes.mesh import normalize_vol
from neuromodes.stats import sigmoid_rescale, zscorew


def test_vol_modes():
    for hemi in ['L', 'R']:
        for structure in ['thalamus', 'hippocampus', 'striatum', 'isocortex']:
            if structure == 'isocortex':
                vol = fetch_example_vol(structure=structure, species='mouse', template='AMBA',
                                        res='200um', hemi=hemi)
            else:
                vol = fetch_example_vol(structure=structure, hemi=hemi)

            # test hetero while we're at it
            hetero = np.abs(np.random.default_rng(0).standard_normal(vol.v.shape[0]))
            solver = EigenSolver(vol).solve(10, hetero=hetero, seed=0)

            # check that evals are in ascending order
            assert np.all(np.diff(solver.evals) > 0), \
                f"Eigenvalues are not sorted in ascending order for {structure} {hemi}."

            # check that modes are mass-orthonormal
            assert is_orthonormal_basis(solver.emodes, mass=solver.mass), \
                f"Eigenmodes are not mass-orthonormal for {structure} {hemi}."

@pytest.fixture(scope="module")
def surf_medmask():
    return fetch_example_surf(res='4k')

@pytest.fixture(scope="module")
def solver(surf_medmask):
    surf, medmask = surf_medmask
    myelinmap = fetch_example_map(data="myelinmap", res="4k")[medmask]
    solver = EigenSolver(surf, mask=medmask) # TODO: just use surf_medmask?
    hetero = sigmoid_rescale(zscorew(myelinmap, solver.mass), steepness=0.5, upper=2.0)
    return solver.compute_lbo(hetero=hetero)

@pytest.fixture(scope="module")
def hetero(solver):
    return solver.hetero

def test_invalid_mask_shape(surf_medmask):
    surf, _ = surf_medmask
    bad_mask = np.ones(10)
    with pytest.raises(ValueError, match=r"mask must have shape \(4002,\)"):
        EigenSolver(surf, mask=bad_mask)

def test_no_hetero(surf_medmask):
    surf, medmask = surf_medmask
    homo_solver = EigenSolver(surf, mask=medmask)
    homo_solver.solve(10) # hardcoded to 10 to match the saved prior_modes

    # Load homogeneous eigenmodes/eigenvalues for comparison
    test_data = Path(__file__).parent / 'test_data'
    prior_modes = np.load(test_data / 'sp-human_tpl-fsLR_den-4k_hemi-L_midthickness-emodes.npy')
    prior_evals = np.load(test_data / 'sp-human_tpl-fsLR_den-4k_hemi-L_midthickness-evals.npy')

    for i in range(1, homo_solver.n_modes):  # TODO: use allclose(np.abs())
        assert np.abs(np.corrcoef(homo_solver.emodes[:, i], prior_modes[:, i])[0, 1]) > 0.99, \
            f'Eigenmode {i} does not match the previously computed homogeneous result.'
        assert np.allclose(homo_solver.evals[i], prior_evals[i], rtol=0.1), \
            f'Eigenvalue {i} does not match the previously computed homogeneous result.'

def test_invalid_hetero_shape(surf_medmask):
    surf, medmask = surf_medmask
    bad_hetero = np.ones(10)
    with pytest.raises(ValueError, match=r"shape \(n_verts,\) = \(3619,\)"):
        EigenSolver(surf, mask=medmask).compute_lbo(hetero=bad_hetero)

def test_nan_hetero(surf_medmask):
    surf, medmask = surf_medmask
    bad_hetero = np.ones(medmask.sum())
    bad_hetero[0] = np.nan
    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        EigenSolver(surf, mask=medmask).compute_lbo(hetero=bad_hetero)

    bad_hetero[0] = np.inf
    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        EigenSolver(surf, mask=medmask).compute_lbo(hetero=bad_hetero)

def test_hetero_ones(surf_medmask):
    surf, medmask = surf_medmask
    hetero = np.ones(sum(medmask))

    # If hetero is all ones, this should give the same stiffness matrix
    homo_solver = EigenSolver(surf, mask=medmask).solve(20)
    hetero_solver = EigenSolver(surf, mask=medmask).solve(20, hetero=hetero)

    assert np.allclose(hetero_solver.evals, homo_solver.evals), \
        'Eigenvalues with hetero=ones do not match homogeneous eigenvalues.'
    for i in range(homo_solver.n_modes):
        assert np.allclose(hetero_solver.emodes[:, i], homo_solver.emodes[:, i], atol=1e-4), \
            f'Eigenmode {i+1} with hetero=ones does not match its homogeneous equivalent.'

def test_real_heteromaps():
    mesh, medmask = fetch_example_surf() # 32k to match included maps
    solver = EigenSolver(mesh, mask=medmask)

    map_names = ['fcgradient1', 'myelinmap', 'ndi', 'odi', 'thickness']
    heteros = np.stack([fetch_example_map(m)[medmask] for m in map_names], axis=1)
    heteros_z = zscorew(heteros, solver.mass)
    heteros_zsig = sigmoid_rescale(heteros_z, upper=2)

    # just test that LBO can be computed without error
    for i in range(len(map_names)):
        solver.compute_lbo(hetero=heteros_zsig[:, i])


def test_gradient_aniso(surf_medmask):
    surf, medmask = surf_medmask
    aniso_solver = EigenSolver(surf, mask=medmask)

    aniso_map = np.random.default_rng(0).standard_normal(aniso_solver.n_verts)

    u1, u2, aniso = aniso_solver.compute_gradient_aniso(aniso_map, beta=1.0)

    assert aniso.shape == (aniso_solver.n_cells, 2), \
        'Gradient-based anisotropy does not have shape (n_triangles, 2).'
    assert u1.shape == u2.shape == (aniso_solver.n_cells, 3), \
        'Gradient-based tangent directions do not have shape (n_triangles, 3).'
    assert np.all(np.isfinite(aniso)), \
        'Gradient-based anisotropy contains non-finite values.'
    assert np.all(aniso > 0), \
        'Gradient-based anisotropy contains non-positive directional factors.'
    np.testing.assert_allclose(aniso[:, 0] * aniso[:, 1], 1)

def test_gradient_aniso_planar_frame_and_basis():
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    geometry = TriaMesh(v=vertices, t=triangles)
    solver = EigenSolver(geometry)
    beta = 0.7

    u1, u2, factors = solver.compute_gradient_aniso(vertices[:, 0], beta=beta)
    np.testing.assert_allclose(u1, np.tile([1.0, 0.0, 0.0], (2, 1)))
    np.testing.assert_allclose(u2, np.tile([0.0, 1.0, 0.0], (2, 1)))
    np.testing.assert_allclose(factors, np.tile([np.exp(-beta), np.exp(beta)], (2, 1)))

    solver.compute_lbo(aniso=factors, aniso_basis=(u1, u2))
    gradient_frame_stiffness = solver.stiffness.toarray()
    isotropic_solver = EigenSolver(geometry)
    isotropic_stiffness = isotropic_solver.stiffness.toarray()
    np.testing.assert_allclose(
        vertices[:, 0] @ gradient_frame_stiffness @ vertices[:, 0],
        np.exp(beta) * (vertices[:, 0] @ isotropic_stiffness @ vertices[:, 0]),
    )
    np.testing.assert_allclose(
        vertices[:, 1] @ gradient_frame_stiffness @ vertices[:, 1],
        np.exp(-beta) * (vertices[:, 1] @ isotropic_stiffness @ vertices[:, 1]),
    )

    explicit_stiffness = np.zeros_like(gradient_frame_stiffness)
    for cell_ind, triangle in enumerate(triangles):
        points = vertices[triangle]
        twice_area = np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0]))
        normal = np.cross(points[1] - points[0], points[2] - points[0]) / twice_area
        shape_gradients = np.array([
            np.cross(normal, points[2] - points[1]),
            np.cross(normal, points[0] - points[2]),
            np.cross(normal, points[1] - points[0]),
        ]) / twice_area
        diffusion = (
            factors[cell_ind, 1] * np.outer(u1[cell_ind], u1[cell_ind])
            + factors[cell_ind, 0] * np.outer(u2[cell_ind], u2[cell_ind])
        )
        local_stiffness = (
            0.5 * twice_area * shape_gradients @ diffusion @ shape_gradients.T
        )
        explicit_stiffness[np.ix_(triangle, triangle)] += local_stiffness
    np.testing.assert_allclose(
        gradient_frame_stiffness, explicit_stiffness, rtol=1e-14, atol=1e-14
    )

    solver.compute_lbo(aniso=factors, aniso_basis=(u2, -u1))
    rotated_frame_stiffness = solver.stiffness.toarray()
    assert not np.allclose(gradient_frame_stiffness, rotated_frame_stiffness)

    with pytest.raises(ValueError, match="aniso_basis requires aniso"):
        EigenSolver(geometry).compute_lbo(aniso_basis=(u1, u2))

def test_gradient_aniso_uses_clipped_95th_percentile(monkeypatch):
    import lapy.diffgeo
    from neuromodes.mesh import compute_gradient_aniso

    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
    ])
    geometry = TriaMesh(v=vertices, t=np.array([[0, 1, 2], [3, 4, 5]]))
    gradients = np.array([[1.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    monkeypatch.setattr(lapy.diffgeo, "tria_compute_gradient", lambda *_: gradients.copy())

    _, _, factors = compute_gradient_aniso(
        geometry, np.arange(vertices.shape[0]), beta=0.5
    )
    expected_magnitude = np.minimum(
        1.0, np.array([1.0, 100.0]) / np.percentile([1.0, 100.0], 95)
    )
    np.testing.assert_allclose(factors[:, 0], np.exp(-0.5 * expected_magnitude))
    np.testing.assert_allclose(factors[:, 1], np.exp(0.5 * expected_magnitude))

def test_gradient_aniso_constant_map_is_isotropic(surf_medmask):
    surf, medmask = surf_medmask
    solver = EigenSolver(surf, mask=medmask)

    u1, u2, factors = solver.compute_gradient_aniso(
        np.ones(solver.n_verts), beta=1.0
    )

    np.testing.assert_allclose(factors, 1)
    np.testing.assert_allclose(np.linalg.norm(u1, axis=1), 1)
    np.testing.assert_allclose(np.linalg.norm(u2, axis=1), 1)
    np.testing.assert_allclose(np.sum(u1 * u2, axis=1), 0, atol=1e-10)

def test_aniso_basis_h5_roundtrip_rebuilds_stiffness(tmp_path):
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    geometry = TriaMesh(v=vertices, t=np.array([[0, 1, 2], [0, 2, 3]]))
    solver = EigenSolver(geometry)
    u1, u2, factors = solver.compute_gradient_aniso(vertices[:, 0], beta=0.6)
    solver.solve(3, aniso=factors, aniso_basis=(u1, u2))

    h5_path = tmp_path / "gradient_aniso.h5"
    solver.write_h5(h5_path, mode="w")
    restored = EigenSolver.read_h5(h5_path)

    assert restored.aniso_basis.shape == (geometry.t.shape[0], 2, 3)
    np.testing.assert_allclose(restored.aniso_basis[:, 0], u1)
    np.testing.assert_allclose(restored.aniso_basis[:, 1], u2)
    expected_stiffness = solver.stiffness.toarray()
    restored._stiffness = None
    np.testing.assert_allclose(restored.stiffness.toarray(), expected_stiffness)

def test_read_h5_without_aniso_basis_uses_curvature_frame(tmp_path):
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    geometry = TriaMesh(v=vertices, t=np.array([[0, 1, 2], [0, 2, 3]]))
    solver = EigenSolver(geometry).solve(2)
    h5_path = tmp_path / "without_basis.h5"
    solver.write_h5(h5_path, mode="w")

    restored = EigenSolver.read_h5(h5_path)

    assert restored.aniso_basis is None

def test_invalid_gradient_aniso_shape(surf_medmask):
    surf, medmask = surf_medmask
    aniso_solver = EigenSolver(surf, mask=medmask)
    bad_map = np.ones(10)

    with pytest.raises(
        ValueError,
        match=r"aniso_map must have shape \(n_verts,\) = \(3619,\)."
    ):
        aniso_solver.compute_gradient_aniso(bad_map, beta=1.0)

def test_gradient_aniso_beta_zero(surf_medmask):
    surf, medmask = surf_medmask
    aniso_solver = EigenSolver(surf, mask=medmask)
    aniso_map = np.random.default_rng(0).standard_normal(aniso_solver.n_verts)

    u1, u2, aniso = aniso_solver.compute_gradient_aniso(aniso_map, beta=0.0)

    homo_iso_solver = EigenSolver(aniso_solver.geometry).solve(10, seed=0)
    homo_aniso_solver = EigenSolver(aniso_solver.geometry).solve(
        10, aniso=aniso, aniso_basis=(u1, u2), seed=0
    )
    np.testing.assert_allclose(
        homo_aniso_solver.stiffness.toarray(), homo_iso_solver.stiffness.toarray(),
        err_msg='Stiffness with beta=0 gradient anisotropy does not match '
                'isotropic stiffness.'
    )
    np.testing.assert_allclose(
        homo_aniso_solver.evals, homo_iso_solver.evals,
        err_msg='Eigenvalues with beta=0 gradient anisotropy do not match '
                'isotropic eigenvalues.'
    )

def test_curvature_aniso_zero(surf_medmask):
    surf, medmask = surf_medmask
    aniso_solver = EigenSolver(surf, mask=medmask)
    iso_solver = EigenSolver(aniso_solver.geometry).solve(10, seed=0)

    for aniso_curv in [0, (0, 0)]:
        aniso = aniso_solver.compute_curvature_aniso(aniso_curv)

        aniso_solver = EigenSolver(aniso_solver.geometry).solve(
            10, aniso=aniso, seed=0
        )
        np.testing.assert_allclose(
            aniso_solver.stiffness.toarray(), iso_solver.stiffness.toarray(),
            err_msg=f'Stiffness with aniso_curv={aniso_curv} does not match '
                    'isotropic stiffness.'
        )
        np.testing.assert_allclose(
            aniso_solver.evals, iso_solver.evals,
            err_msg=f'Eigenvalues with aniso_curv={aniso_curv} do not match '
                    'isotropic eigenvalues.'
        )

def test_invalid_aniso_shape(surf_medmask):
    surf, medmask = surf_medmask
    aniso_solver = EigenSolver(surf, mask=medmask)
    bad_aniso = np.ones((aniso_solver.n_verts, 2))

    with pytest.raises(
        ValueError,
        match=(
            rf"aniso must have shape \(n_triangles, 2\) = "
            rf"\({aniso_solver.n_cells}, 2\)\."
        )
    ):
        aniso_solver.compute_lbo(aniso=bad_aniso)

def test_aniso_unsupported_for_volumes():
    geometry = TetMesh(
        v=np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]),
        t=np.array([[0, 1, 2, 3]]),
    )
    solver = EigenSolver(geometry)

    with pytest.raises(ValueError, match="aniso is only supported for surface meshes"):
        solver.compute_lbo(aniso=np.ones((solver.n_cells, 2)))

def test_invalid_aniso_values(surf_medmask):
    surf, medmask = surf_medmask
    aniso_solver = EigenSolver(surf, mask=medmask)
    bad_aniso = np.ones((aniso_solver.n_cells, 2))
    bad_aniso[0, 0] = np.nan

    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        aniso_solver.compute_lbo(aniso=bad_aniso)

def test_aniso_modes(surf_medmask):
    surf, medmask = surf_medmask
    aniso_solver = EigenSolver(surf, mask=medmask)
    aniso_map = np.random.default_rng(0).standard_normal(aniso_solver.n_verts)
    u1, u2, aniso = aniso_solver.compute_gradient_aniso(aniso_map, beta=1.0)

    aniso_solver = EigenSolver(aniso_solver.geometry).solve(
        10, aniso=aniso, aniso_basis=(u1, u2), seed=0
    )

    assert np.all(np.diff(aniso_solver.evals) > 0), \
        'Anisotropic eigenvalues are not sorted in ascending order.'
    assert is_orthonormal_basis(aniso_solver.emodes, mass=aniso_solver.mass), \
        'Anisotropic eigenmodes are not mass-orthonormal.'

def test_symmetric_mass(solver):
    diff = solver.mass - solver.mass.transpose()
    assert abs(diff).max() == 0, 'Mass matrix is not symmetric.'

def test_mass_rowsums(solver):
    mass_rowsums = solver.mass.sum(axis=1).A1
    mass_lumped = EigenSolver(solver.geometry).compute_lbo(lump=True).mass.data
    np.testing.assert_allclose(mass_rowsums, mass_lumped,
                                  err_msg='Mass matrix row sums do not match lumped mass diagonal.')

def test_symmetric_stiffness(solver):
    diff = solver.stiffness - solver.stiffness.transpose()
    assert abs(diff).max() == 0, 'Stiffness matrix is not symmetric.'

def test_stiffness_rowsums(solver):
    assert abs(solver.stiffness.sum(axis=1)).max() < 2e-6
        
def test_seeded_modes(solver):
    n_modes = 16
    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, seed=36)
    emodes1 = solver.emodes.copy()
    evals1 = solver.evals.copy()

    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, seed=36)
    emodes2 = solver.emodes.copy()
    evals2 = solver.evals.copy()

    assert (emodes1 == emodes2).all(), 'Modes from same seed are not identical.'
    assert (evals1 == evals2).all(), 'Eigenvalues from same seed are not identical.'

    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, seed=37)
    emodes3 = solver.emodes.copy()
    evals3 = solver.evals.copy()

    assert not (emodes1 == emodes3).all(), 'Modes from different seeds should not be identical.'
    assert not (evals1 == evals3).all(), 'Eigenvalues from different seeds should not be identical.'

def test_generator_seeded_modes(solver):
    n_modes = 16
    rng = np.random.default_rng(0)
    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, seed=rng)
    emodes1 = solver.emodes.copy()
    evals1 = solver.evals.copy()

    # Reset the generator to ensure the same sequence of random numbers
    rng = np.random.default_rng(0)
    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, seed=rng)
    emodes2 = solver.emodes.copy()
    evals2 = solver.evals.copy()
    assert (emodes1 == emodes2).all(), 'Modes from same seed generator are not identical.'
    assert (evals1 == evals2).all(), 'Eigenvalues from same seed generator are not identical.'

    rng = np.random.default_rng(1)
    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, seed=rng)
    emodes3 = solver.emodes.copy()
    evals3 = solver.evals.copy()
    assert not (emodes1 == emodes3).all(), 'Modes from different seed generators are identical.'
    assert not (evals1 == evals3).all(), 'Eigenvalues from different seed generators are identical.'

def test_vector_seeded_modes(solver):
    n_modes = 16
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(size=solver.n_verts)

    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, v0=v0)
    emodes1 = solver.emodes.copy()
    evals1 = solver.evals.copy()

    # Reuse the same seed vector
    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False, v0=v0)
    emodes2 = solver.emodes.copy()
    evals2 = solver.evals.copy()

    assert (emodes1 == emodes2).all(), 'Modes from same seed vector are not identical.'
    assert (evals1 == evals2).all(), 'Eigenvalues from same seed vector are not identical.'

    v0_diff = rng.standard_normal(size=solver.n_verts)

    solver.solve(n_modes, hetero=solver.hetero, align_emodes=False, set_emode1=False,
                 v0=v0_diff)
    emodes3 = solver.emodes.copy()
    evals3 = solver.evals.copy()

    assert not (emodes1 == emodes3).all(), 'Modes from different seed vectors are identical.'
    assert not (evals1 == evals3).all(), 'Eigenvalues from different seed vectors are identical.'

def test_invalid_vector_seed(solver):
    with pytest.raises(ValueError,
                       match=r"v0 must have shape \(n_verts,\) = \(3619,\)."):
        solver.solve(2400, v0=np.ones(10))

def test_reading_writing_h5_all_features(solver, tmp_path):
    h5_path = tmp_path / "solver.h5"    
    solver.write_h5(h5_path, mode='w')
    solver2 = EigenSolver.read_h5(h5_path)

    assert solver2.dtype == solver.dtype

    attrs = ['lump', 'use_cholmod', 'n_verts', 'n_modes']
    for attr in attrs:
        assert getattr(solver2, attr) == getattr(solver, attr), f"Attribute '{attr}' read from HDF5 does not match."

    dense = ['hetero', 'mask', 'emodes', 'evals']
    for d in dense:
        assert np.allclose(getattr(solver2, d), getattr(solver, d)), f"Dataset '{d}' read from HDF5 does not match."

    sparse = ['mass', 'stiffness']
    for s in sparse:
        assert np.allclose(getattr(solver2, s).toarray(), getattr(solver, s).toarray()), f"Sparse dataset '{s}' read from HDF5 does not match."

def test_float32_dtype_roundtrip(solver, tmp_path):
    solver32 = EigenSolver(solver.geometry, dtype=np.float32).solve(
        10, hetero=solver.hetero
    )
    assert solver32.emodes.dtype == np.float32
    assert solver32.evals.dtype == np.float32
    assert solver32.stiffness.dtype == np.float32
    assert solver32.mass.dtype == np.float32
    assert solver32.dtype == np.dtype(np.float32)

    surface_solver = EigenSolver(solver.geometry, dtype=np.float32).compute_lbo()
    assert surface_solver.stiffness.dtype == np.float32
    assert surface_solver.mass.dtype == np.float32
    assert EigenSolver(solver.geometry, dtype=np.float32).mass.dtype == np.float32

    vertices = np.array([
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.]
    ])
    tetra = TetMesh(vertices, np.array([[0, 1, 2, 3]]))
    volume_solver = EigenSolver(tetra, dtype=np.float32).compute_lbo()
    volume_hetero_solver = EigenSolver(tetra, dtype=np.float32).compute_lbo(
        hetero=np.ones(4)
    )
    assert volume_solver.stiffness.dtype == np.float32
    assert volume_solver.mass.dtype == np.float32
    assert volume_hetero_solver.stiffness.dtype == np.float32
    assert volume_hetero_solver.mass.dtype == np.float32

    h5_path = tmp_path / "solver_float32.h5"
    solver32.write_h5(h5_path, mode='w')
    loaded = EigenSolver.read_h5(h5_path)
    assert loaded.dtype == np.dtype(np.float32)
    assert loaded.emodes.dtype == np.float32
    assert loaded.evals.dtype == np.float32

    with pytest.raises(ValueError, match="dtype must be np.float32 or np.float64"):
        EigenSolver(solver.geometry, dtype=np.int32)

def test_reading_writing_h5_some_modes(solver, tmp_path):
    alln = solver.n_modes
    halfn = solver.n_modes // 2
    error_msg = "Unexpected number of modes read from HDF5."

    # write default modes and see how many are read back
    h5_path = tmp_path / "solver_default.h5"
    solver.write_h5(h5_path, mode='w', n_modes=None)
    
    solver2 = EigenSolver.read_h5(h5_path, n_modes=None)
    np.testing.assert_allclose(solver2.emodes, solver.emodes, err_msg=error_msg)

    solver2 = EigenSolver.read_h5(h5_path, n_modes=halfn)
    np.testing.assert_allclose(solver2.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

    solver2 = EigenSolver.read_h5(h5_path, n_modes=alln)
    np.testing.assert_allclose(solver2.emodes, solver.emodes[:, :alln], err_msg=error_msg)

    # write alln modes and see how many are read back
    h5_path = tmp_path / "solver_all.h5"
    solver.write_h5(h5_path, mode='w', n_modes=alln)

    solver3 = EigenSolver.read_h5(h5_path, n_modes=None)
    np.testing.assert_allclose(solver3.emodes, solver.emodes, err_msg=error_msg)

    solver3 = EigenSolver.read_h5(h5_path, n_modes=halfn)
    np.testing.assert_allclose(solver3.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

    solver3 = EigenSolver.read_h5(h5_path, n_modes=alln)
    np.testing.assert_allclose(solver3.emodes, solver.emodes[:, :alln], err_msg=error_msg)

    # write halfn modes and see how many are read back
    h5_path = tmp_path / "solver_half.h5"
    solver.write_h5(h5_path, mode='w', n_modes=halfn)

    solver4 = EigenSolver.read_h5(h5_path, n_modes=None)
    np.testing.assert_allclose(solver4.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

    solver4 = EigenSolver.read_h5(h5_path, n_modes=halfn)
    np.testing.assert_allclose(solver4.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

def test_unaligned_modes(solver, surf_medmask):
    emodes = solver.emodes
    surf, medmask = surf_medmask
    emodes_unalign = EigenSolver(
        surf, mask=medmask
    ).solve(solver.n_modes, hetero=solver.hetero, align_emodes=False).emodes
    emodes = align_basis(emodes_unalign)
    
    assert not np.all(emodes_unalign[0, :] >= 0), \
        'Unaligned first vertex should have both positive and negative values.'
    assert np.all(emodes[0, :] >= 0), 'Aligned first vertex has negative values.'
    assert (abs(emodes) == abs(emodes_unalign)).all(), \
    'Absolute values of unaligned modes do not match those of aligned modes.'

def test_solve_lumped_mass(solver, surf_medmask):
    surf, medmask = surf_medmask

    # Get modes after solving with lumped mass matrix
    emodes_lump = EigenSolver(surf, mask=medmask).solve(solver.n_modes, hetero=solver.hetero,
                                                        lump=True).emodes

    for i in range(1, solver.n_modes):
        mse = np.mean((solver.emodes[:, i] - emodes_lump[:, i])**2)
        assert mse < 1e-4, f'Mode {i} has MSE {mse:.2e} between lumped and consistent mass ' \
            'solutions, which is above the threshold of 1e-4.'

def test_solutions(solver):
    emodes = solver.emodes
    evals = solver.evals

    assert emodes.shape == (solver.n_verts,
                           solver.n_modes), (f'Eigenmodes have shape {emodes.shape}, should be '
                                            f'{(solver.n_verts, solver.n_modes)}.')
    assert len(evals) == solver.n_modes, (f'Eigenvalues has length {len(evals)}, should be '
                                         f'{solver.n_modes}.')
    assert np.all(np.diff(evals) > 0), 'Eigenvalues are not sorted in descending order.'

def test_n_modes_consistency(solver, surf_medmask):
    surf, medmask = surf_medmask

    # Solve for more modes and check that the first 16 modes are approximately the same
    # TODO: may as well use 100 modes in the fixture and instead solve for fewer here?
    solver.solve(16, hetero=solver.hetero, set_emode1=False, align_emodes=True)
    solver2 = EigenSolver(surf, mask=medmask).solve(100, hetero=solver.hetero, set_emode1=False,
                                                    align_emodes=True)
    assert np.allclose(solver.emodes, solver2.emodes[:, :16], atol=1e-4), \
        'Modes differ when solving for different n_modes.'
    
def test_normalized_surf(solver):
    surf = solver.geometry
    solver.solve(16, hetero=solver.hetero)

    # Use LaPy to normalize evals
    evals_lapy = normalize_ev(surf, solver.evals)

    # Normalize mesh before EigenSolver
    surf_norm = surf.__class__(surf.v, surf.t)  # Avoid in-place modification
    surf_norm.normalize_()
    solver_norm = EigenSolver(surf_norm).solve(16, hetero=solver.hetero)

    # Check that evals match between the two normalization approaches
    assert np.allclose(evals_lapy, solver_norm.evals, atol=1e-20), \
    'Evals from LaPy normalization do not match evals from EigenSolver normalization.'

def test_normalized_vol():
    # Above test but for volumes
    hippo = fetch_example_vol('hippocampus')

    volser = EigenSolver(hippo).solve(16, seed=0)
    evals_lapy = normalize_ev(volser.geometry, volser.evals)
    volser_norm = EigenSolver(normalize_vol(hippo)).solve(16, seed=0)

    assert np.allclose(evals_lapy, volser_norm.evals, atol=1e-20), \
    'Evals from LaPy normalization do not match evals from EigenSolver normalization.'

def test_constant_mode1(solver, surf_medmask):
    surf, medmask = surf_medmask
    emode1 = solver.emodes[:, 0]
    
    solver_unset = EigenSolver(surf, mask=medmask).solve(2, hetero=solver.hetero, set_emode1=False)
    emode1_unfixed = solver_unset.emodes[:, 0]
    eval1_unfixed = solver_unset.evals[0]

    assert (emode1 == emode1[0]).all(), 'Fixed first mode is not exactly constant.'
    assert not (emode1_unfixed == emode1_unfixed[0]).all(), \
        'Unfixed first mode is exactly constant.'
    assert np.allclose(emode1_unfixed, emode1[0],
                       atol=1e-4), 'Unfixed first mode is not approximately constant.'
    assert np.isclose(np.mean(emode1_unfixed), emode1[0],
                      atol=1e-6), 'Mean of unfixed first mode is not close to fixed value.'
    assert eval1_unfixed < 1e-6, 'First eigenvalue of unfixed first mode is not close to 0.'

def test_positive_sigma(solver, surf_medmask):
    surf, medmask = surf_medmask
    emodes = solver.emodes
    evals = solver.evals

    with pytest.warns(UserWarning, match=r"emodes\[:, 0\] will not be set"):
        solver_pos_sigma = EigenSolver(surf, mask=medmask).solve(solver.n_modes,
                                                                 hetero=solver.hetero, sigma=1e-4)
    emodes_pos_sigma = solver_pos_sigma.emodes
    evals_pos_sigma = solver_pos_sigma.evals

    assert np.allclose(evals, evals_pos_sigma, atol=1e-4), \
        'Eigenvalues differ with positive sigma.'
    assert np.allclose(emodes, emodes_pos_sigma, atol=1e-4), \
        'Eigenmodes differ with positive sigma.'

def test_check_orthonorm(solver):
    emodes = solver.emodes

    # Check that modes are not orthonormal in Euclidean space
    assert not is_orthonormal_basis(emodes)

    emodes[:, 0] += 0.1 # Destroy mass-orthonormality by changing first mode's value

    assert not is_orthonormal_basis(emodes, solver.mass)

def test_check_euclidean_orthonorm():
    # Create orthonormal vectors in Euclidean space
    vecs = np.eye(5)[:, [2, 0, 4, 1]]

    assert is_orthonormal_basis(vecs)
    assert is_orthonormal_basis(vecs, mass=np.eye(5)) # type: ignore
    assert not is_orthonormal_basis(vecs, mass=np.ones((5, 5))) # type: ignore

def test_get_eigengroup_inds(solver):
    # Test that function returns correct groups for 8 modes
    groups = get_eigengroup_inds(8)
    expected_groups = [np.array([0]), np.array([1, 2, 3]), np.array([4, 5, 6, 7])]
    for g, expected in zip(groups, expected_groups):
        assert np.array_equal(g, expected), f'Expected group {expected}, got {g}.'

    # Check on solver
    groups = get_eigengroup_inds(solver.n_modes)
    last_mode = groups[-1][-1] + 1
    assert solver.emodes[:, :last_mode].shape == solver.emodes.shape, \
        'Last eigengroup indices do not match number of modes.'

# TODO: cache validation tests